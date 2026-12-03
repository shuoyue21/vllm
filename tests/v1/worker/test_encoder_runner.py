# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for EncoderRunner.gather_mm_embeddings (model runner V2).

Covers the speculative-drafter encoder-cache handling: the drafter reads one
position ahead of the target model (`draft_lookahead`). The +1 look-ahead
feature past the processed boundary is used when its encoder output is present
and tolerated (token-embedding fallback) when it is not, while a miss within
the processed range still fails loudly.
"""

import weakref
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.models.interfaces import SupportsEncoderCudaGraph
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    MultiModalSharedField,
    PlaceholderRange,
)
from vllm.multimodal.utils import get_mm_embedding_modality_masks
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.utils import reserve_encoder_cache_residency

pytestmark = pytest.mark.cpu_test

HIDDEN = 4


@pytest.mark.parametrize(
    "enabled,enforce_eager,supported,expected",
    [
        (True, False, True, True),
        (False, False, True, False),
        (True, True, True, False),
        (True, False, False, False),
    ],
)
def test_encoder_graph_configuration(enabled, enforce_eager, supported, expected):
    """Encoder graph eligibility is independent of decoder graph mode."""
    config = MagicMock()
    config.model_config.enforce_eager = enforce_eager
    config.model_config.dtype = torch.float32
    config.model_config.get_inputs_embeds_size.return_value = HIDDEN
    config.scheduler_config.max_num_batched_tokens = 8
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    config.compilation_config.cudagraph_mm_encoder = enabled
    model = MagicMock(spec=SupportsEncoderCudaGraph) if supported else torch.nn.Module()
    state = _model_state(EncoderCache())
    with patch("vllm.v1.worker.gpu.model_states.interface.EncoderCudaGraphManager"):
        ModelState.__init__(state, config, model, state.encoder_cache, state.device)
    assert state.encoder_runner.has_cudagraph() is expected


def test_encoder_graph_unsupported_modality_uses_eager_output():
    """An image graph must not intercept another modality's encoder output."""
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    runner = _make_runner([], [])
    output = torch.ones(2, HIDDEN)
    runner.model = MagicMock()
    runner.model.embed_multimodal.return_value = [output]
    manager = MagicMock(spec=EncoderCudaGraphManager)
    manager.config = SimpleNamespace(modalities=["image"])
    manager.is_captured.return_value = True
    manager.supports_modality.side_effect = lambda modality: (
        EncoderCudaGraphManager.supports_modality(manager, modality)
    )
    manager.supports_batch.side_effect = lambda modality, mm_kwargs: (
        EncoderCudaGraphManager.supports_batch(manager, modality, mm_kwargs)
    )
    runner.cudagraph_manager = manager
    with patch(
        "vllm.v1.worker.gpu.mm.encoder_runner.group_and_batch_mm_kwargs",
        return_value=[("audio", 1, {"audio_values": torch.zeros(2)})],
    ):
        result = runner.execute_mm_encoder([("audio", MagicMock())])
    assert len(result) == 1
    assert result[0] is output
    manager.execute.assert_not_called()


def _model_state(cache: EncoderCache) -> MagicMock:
    """A mock ModelState backed by a real EncoderCache."""
    state = MagicMock()
    state.encoder_cache = cache
    state.device = torch.device("cpu")
    return state


def _embeds_item(embeds: torch.Tensor) -> MultiModalKwargsItem:
    """A `prompt_embeds` kwargs item, as the HF renderer builds it."""
    return MultiModalKwargsItem(
        {
            "embedding": MultiModalFieldElem(
                data=embeds, field=MultiModalSharedField(batch_size=1)
            )
        }
    )


def _feature(identifier: str, offset: int, length: int) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


def _make_runner(
    features: list[MultiModalFeatureSpec],
    cached: list[MultiModalFeatureSpec],
) -> EncoderRunner:
    cache = EncoderCache()
    cache.mm_features["req0"] = features
    for f in cached:
        length = f.mm_position.get_num_embeds()
        cache.encoder_outputs[f.identifier] = torch.arange(
            length * HIDDEN, dtype=torch.float32
        ).reshape(length, HIDDEN)
    return EncoderRunner(
        model=None,  # unused by gather_mm_embeddings
        max_num_tokens=64,
        hidden_size=HIDDEN,
        encoder_cache=cache,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )


def _gather(
    runner: EncoderRunner,
    *,
    num_scheduled: int,
    draft_lookahead: int,
    num_computed: int = 0,
):
    # Single prefilling request, prefill_len large.
    return runner.gather_mm_embeddings(
        req_ids=["req0"],
        total_num_scheduled_tokens=num_scheduled,
        num_scheduled_tokens=np.array([num_scheduled]),
        query_start_loc=np.array([0]),
        prefill_lens=np.array([1000]),
        num_computed_tokens=np.array([num_computed]),
        draft_lookahead=draft_lookahead,
    )


def test_empty_pcp_segment_inside_image_span():
    """An idle PCP rank must not gather a zero-width slice of an image."""
    feature = _feature("image", offset=8, length=10)
    runner = _make_runner([feature], cached=[feature])

    mm_embeds, is_mm_embed = _gather(
        runner, num_scheduled=0, num_computed=10, draft_lookahead=0
    )

    assert mm_embeds == []
    assert is_mm_embed.numel() == 0


@pytest.mark.parametrize("with_embed_mask", [False, True])
def test_pcp_segments_gather_image_embeddings_in_local_order(with_embed_mask):
    """Repeated request IDs use each segment's absolute image offset."""
    feature = _feature("image", offset=8, length=10)
    if with_embed_mask:
        feature = replace(
            feature,
            mm_position=PlaceholderRange(
                offset=8,
                length=10,
                is_embed=torch.tensor(
                    [True, False, True, True, False, True, True, False, True, True]
                ),
            ),
        )
    runner = _make_runner([feature], cached=[feature])
    image = runner.encoder_cache.encoder_outputs[feature.identifier]
    # A leading text row, two noncontiguous parts of the same image, and an
    # empty PCP segment whose cursor is inside the image.
    starts = np.array([6, 14, 10])
    lengths = np.array([5, 5, 0])
    mm_embeds, is_mm_embed = runner.gather_mm_embeddings(
        req_ids=["req0"] * 3,
        total_num_scheduled_tokens=10,
        num_scheduled_tokens=lengths,
        query_start_loc=np.array([0, 5, 10, 10]),
        prefill_lens=np.full(3, 1000),
        num_computed_tokens=starts,
    )

    assert len(mm_embeds) == 2
    if with_embed_mask:
        expected = [image[:2], image[4:7]]
        expected_mask = [
            False,
            False,
            True,
            False,
            True,
            True,
            False,
            True,
            True,
            False,
        ]
    else:
        expected = [image[:3], image[6:10]]
        expected_mask = [False, False, True, True, True, True, True, True, True, False]
    for actual, reference in zip(mm_embeds, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert is_mm_embed.tolist() == expected_mask


def test_draft_lookahead_uses_boundary_feature_when_cached():
    """The drafter's +1 look-ahead can reach the feature at offset ==
    processed_end (the next chunk). When its encoder output is already cached
    (the scheduler encoded it ahead), it is used for the look-ahead position
    rather than ignored."""
    f0 = _feature("h0", offset=0, length=8)
    f1 = _feature("h1", offset=8, length=8)  # starts exactly at processed_end
    runner = _make_runner([f0, f1], cached=[f0, f1])

    mm_embeds, is_mm_embed = _gather(runner, num_scheduled=8, draft_lookahead=1)

    # f0 covers positions 0..6 (+1 skew); f1's first embed covers position 7.
    assert len(mm_embeds) == 2
    assert [e.modality for e in mm_embeds] == ["image", "image"]
    assert bool(is_mm_embed[7])
    assert int(is_mm_embed.sum()) == 8


def test_draft_lookahead_tolerates_missing_boundary_feature():
    """When the +1 look-ahead feature past the processed boundary is not yet
    encoded, fall back to the token embedding (the draft token is verified by
    the target) instead of raising."""
    f0 = _feature("h0", offset=0, length=8)
    f1 = _feature("h1", offset=8, length=8)  # boundary feature, not cached
    runner = _make_runner([f0, f1], cached=[f0])

    mm_embeds, is_mm_embed = _gather(runner, num_scheduled=8, draft_lookahead=1)

    # Only f0 is gathered; f1's boundary position falls back silently.
    assert len(mm_embeds) == 1
    assert [e.modality for e in mm_embeds] == ["image"]
    assert not bool(is_mm_embed[7])
    assert int(is_mm_embed.sum()) == 7


@pytest.mark.parametrize("draft_lookahead", [1, 3])
@pytest.mark.parametrize("num_computed", [8, 9])
def test_draft_lookahead_ignores_freed_feature(draft_lookahead, num_computed):
    """A consumed feature may be freed without removing its request metadata."""
    freed = _feature("freed", offset=0, length=8)
    current = _feature("current", offset=8, length=8)
    runner = _make_runner([freed, current], cached=[freed, current])
    runner.encoder_cache.free_encoder_cache(freed.identifier)

    mm_embeds, is_mm_embed = _gather(
        runner,
        num_scheduled=4,
        draft_lookahead=draft_lookahead,
        num_computed=num_computed,
    )

    start = num_computed + draft_lookahead - current.mm_position.offset
    expected = runner.encoder_cache.encoder_outputs[current.identifier][
        start : start + 4
    ]
    assert len(mm_embeds) == 1
    torch.testing.assert_close(mm_embeds[0], expected)
    assert is_mm_embed.tolist() == [True] * 4


def test_draft_lookahead_raises_on_interior_miss():
    """A miss for a feature within the processed range (not the look-ahead
    boundary) is a real invariant violation and must fail loudly, even on the
    drafter path."""
    f0 = _feature("h0", offset=0, length=8)  # interior, within processed range
    runner = _make_runner([f0], cached=[])

    with pytest.raises(RuntimeError, match="Encoder cache miss"):
        _gather(runner, num_scheduled=8, draft_lookahead=1)


def test_target_path_raises_on_encoder_cache_miss():
    """On the target path (no look-ahead) a miss is a real invariant
    violation and must fail loudly."""
    f0 = _feature("h0", offset=0, length=8)
    runner = _make_runner([f0], cached=[])

    with pytest.raises(RuntimeError, match="Encoder cache miss"):
        _gather(runner, num_scheduled=8, draft_lookahead=0)


@pytest.mark.parametrize("draft_lookahead", [0, 1])
def test_multi_request_batch_gathers_per_request(draft_lookahead):
    """Two prefilling requests in one batch: per-request query bounds must be
    indexed by request, not applied as whole arrays."""
    a0 = _feature("a0", offset=0, length=8)
    b0 = _feature("b0", offset=0, length=8)
    cache = EncoderCache()
    cache.mm_features["req0"] = [a0]
    cache.mm_features["req1"] = [b0]
    for f in (a0, b0):
        cache.encoder_outputs[f.identifier] = torch.arange(
            f.mm_position.length * HIDDEN, dtype=torch.float32
        ).reshape(f.mm_position.length, HIDDEN)
    runner = EncoderRunner(
        model=None,
        max_num_tokens=64,
        hidden_size=HIDDEN,
        encoder_cache=cache,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    mm_embeds, is_mm_embed = runner.gather_mm_embeddings(
        req_ids=["req0", "req1"],
        total_num_scheduled_tokens=16,
        num_scheduled_tokens=np.array([8, 8]),
        query_start_loc=np.array([0, 8]),
        prefill_lens=np.array([1000, 1000]),
        num_computed_tokens=np.array([0, 0]),
        draft_lookahead=draft_lookahead,
    )

    # Both requests contribute a feature; with the +1 skew each marks 7 of its
    # 8 positions (the skew drops one), otherwise all 8.
    assert len(mm_embeds) == 2
    assert [e.modality for e in mm_embeds] == ["image", "image"]
    assert int(is_mm_embed.sum()) == (14 if draft_lookahead else 16)


def test_gather_preserves_mixed_modalities():
    """Modalities must be attached on tensors in gather order."""
    video = MultiModalFeatureSpec(
        data=None,
        modality="video",
        identifier="v0",
        mm_position=PlaceholderRange(offset=0, length=4),
    )
    audio = MultiModalFeatureSpec(
        data=None,
        modality="audio",
        identifier="a0",
        mm_position=PlaceholderRange(offset=4, length=4),
    )
    runner = _make_runner([video, audio], cached=[video, audio])

    mm_embeds, is_mm_embed = _gather(runner, num_scheduled=8, draft_lookahead=0)

    assert len(mm_embeds) == 2
    assert [e.modality for e in mm_embeds] == ["video", "audio"]
    assert int(is_mm_embed.sum()) == 8


def test_execute_mm_encoder_caches_outputs_without_gathering():
    """An encoder instance encodes and publishes, and must stop there.

    `ModelState.execute_mm_encoder` is the half of `get_mm_embeddings` that an
    EPD encoder instance needs: it runs no language model, so gathering would
    build an `inputs_embeds` nobody reads -- and the gather raises
    `Encoder cache miss` for any scheduled item absent from the local cache,
    which on a producer takes the whole engine down (the scheduler hands it
    items the connector already holds, and a producer has no load path).
    """
    cache = EncoderCache()
    state = _model_state(cache)
    embedding = torch.ones(2, HIDDEN)
    # (mm_hashes, [(modality, kwargs item), ...]), as prepare_mm_inputs returns.
    state.encoder_runner.prepare_mm_inputs.return_value = (
        ["hash0"],
        [("image", MagicMock())],
    )
    state.encoder_runner.execute_mm_encoder.return_value = [embedding]

    ModelState.execute_mm_encoder(state, {"req0": [0]})

    assert cache.encoder_outputs == {"hash0": embedding}
    state.encoder_runner.gather_mm_embeddings.assert_not_called()


def test_execute_mm_encoder_sorts_by_modality():
    """Items are encoded sorted by modality; outputs keep the input order."""
    mm_kwargs = [("video", 0), ("image", 1), ("video", 2), ("image", 3)]
    runner = _make_runner([], [])
    runner.model = MagicMock()
    runner.model.embed_multimodal.side_effect = lambda x: [torch.full((1, 1), x)]
    with patch(
        "vllm.v1.worker.gpu.mm.encoder_runner.group_and_batch_mm_kwargs",
        side_effect=lambda items, **_: [(m, 1, {"x": x}) for m, x in items],
    ) as group:
        outputs = runner.execute_mm_encoder(mm_kwargs)
    assert group.call_args.args[0] == [mm_kwargs[i] for i in (1, 3, 0, 2)]
    assert [int(o) for o in outputs] == [0, 1, 2, 3]


def test_execute_mm_encoder_is_a_noop_without_scheduled_items():
    """A step that schedules no encoder input must not touch the encoder."""
    cache = EncoderCache()
    state = _model_state(cache)
    state.encoder_runner.prepare_mm_inputs.return_value = ([], [])

    ModelState.execute_mm_encoder(state, {})

    assert not cache.encoder_outputs
    state.encoder_runner.execute_mm_encoder.assert_not_called()


def _pe_feature(identifier: str, embeds: torch.Tensor, offset: int = 0):
    return MultiModalFeatureSpec(
        data=_embeds_item(embeds),
        modality="prompt_embeds",
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=embeds.shape[0]),
    )


def test_prepare_mm_inputs_passes_prompt_embeds_through():
    """`prompt_embeds` is already in embedding space, so no encoder may run.

    The renderer delivers prompt_embeds mixed with real media as an ordinary MM
    modality. prepare_mm_inputs must cache the tensor directly and keep it out
    of the encoder batch -- the vision encoder cannot consume it, and a missing
    cache entry makes the subsequent gather raise "Encoder cache miss".
    """
    prompt_embeds = torch.arange(2 * HIDDEN, dtype=torch.float32).view(2, HIDDEN)
    image_feature = MultiModalFeatureSpec(
        data=MagicMock(),
        modality="image",
        identifier="hash_img",
        mm_position=PlaceholderRange(offset=2, length=2),
    )
    runner = _make_runner(
        [_pe_feature("hash_pe", prompt_embeds), image_feature], cached=[]
    )

    mm_hashes, mm_kwargs = runner.prepare_mm_inputs({"req0": [0, 1]})

    # Only the image remains for the encoder; the embeds are already cached.
    assert mm_hashes == ["hash_img"]
    assert [modality for modality, _ in mm_kwargs] == ["image"]
    assert torch.equal(runner.encoder_cache.encoder_outputs["hash_pe"], prompt_embeds)


def test_prepare_mm_inputs_skips_cached_prompt_embeds():
    """A prompt_embeds item already in the cache must not be re-uploaded."""
    prompt_embeds = torch.ones(3, HIDDEN)
    feature = _pe_feature("hash_pe", prompt_embeds)
    runner = _make_runner([feature], cached=[feature])
    sentinel = runner.encoder_cache.encoder_outputs["hash_pe"]

    mm_hashes, mm_kwargs = runner.prepare_mm_inputs({"req0": [0]})

    assert mm_hashes == [] and mm_kwargs == []
    assert runner.encoder_cache.encoder_outputs["hash_pe"] is sentinel


def test_execute_mm_encoder_skips_encoder_for_prompt_embeds_only():
    """A batch of nothing but prompt_embeds must not invoke the encoder."""
    prompt_embeds = torch.ones(3, HIDDEN)
    runner = _make_runner([_pe_feature("hash_pe", prompt_embeds)], cached=[])
    state = _model_state(runner.encoder_cache)
    state.encoder_runner.prepare_mm_inputs.side_effect = runner.prepare_mm_inputs

    ModelState.execute_mm_encoder(state, {"req0": [0]})

    state.encoder_runner.execute_mm_encoder.assert_not_called()
    assert torch.equal(runner.encoder_cache.encoder_outputs["hash_pe"], prompt_embeds)


def test_encoder_timing_stats_registry():
    runner = _make_runner([], [])
    runner.enable_timing = True

    with runner.timed_encoder_operation({"r1"}):
        pass
    with runner.timed_encoder_operation({"r1"}):
        pass

    stats = runner.get_encoder_timing_stats()
    assert set(stats) == {"r1"}
    assert stats["r1"]["num_encoder_calls"] == 2
    assert stats["r1"]["encoder_forward_secs"] >= 0
    assert runner.get_encoder_timing_stats() == {}


def test_consumed_cpu_input_updates_are_request_local_and_replayable():
    """Release one occurrence, keep layout/embeddings, then restore encode input."""
    pixels = torch.ones(8, HIDDEN)
    feature = replace(_feature("same", 0, 8), data=_embeds_item(pixels))
    later = replace(feature, mm_position=PlaceholderRange(offset=16, length=8))
    source = [feature, later]
    cache = EncoderCache()
    cache.add_request("a", source)
    cache.add_request("b", source)
    cache.encoder_outputs["same"] = torch.ones(8, HIDDEN)
    cache.update_encoder_inputs("a", {0: None})
    assert cache.mm_features["a"][0].data is None
    assert cache.mm_features["a"][0].mm_position is feature.mm_position
    assert cache.mm_features["a"][1].data is feature.data
    assert cache.mm_features["b"][0].data is feature.data
    assert source[0].data is not None
    assert "same" in cache.encoder_outputs
    cache.free_encoder_cache("same")
    cache.update_encoder_inputs("a", {0: source[0].data})
    runner = EncoderRunner(
        model=torch.nn.Module(),
        max_num_tokens=32,
        hidden_size=HIDDEN,
        encoder_cache=cache,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    hashes, inputs = runner.prepare_mm_inputs({"a": [0]})
    assert hashes == ["same"]
    assert inputs == [(feature.modality, feature.data)]


def test_consumed_cpu_input_releases_storage_before_request_finishes():
    """The request may stay alive after its worker-owned storage is freed."""
    cache = EncoderCache()
    pixels = torch.ones(8, HIDDEN)
    ref = weakref.ref(pixels)
    cache.add_request("a", [replace(_feature("h", 0, 8), data=_embeds_item(pixels))])
    del pixels
    assert ref() is not None
    cache.update_encoder_inputs("a", {0: None})
    assert ref() is None
    assert "a" in cache.mm_features


# ------------------ encoder cache residency profiling ------------------ #
def _dummy_outputs(num_items: int, tokens: int, hidden: int = 16):
    return [torch.zeros(tokens, hidden, dtype=torch.bfloat16) for _ in range(num_items)]


def test_residency_reservation_covers_the_cache_shortfall():
    """The dummy batch only covers the compute budget; the cache may hold more."""
    cache: dict[str, torch.Tensor] = {}
    outputs = _dummy_outputs(num_items=2, tokens=100)

    cache_bytes = reserve_encoder_cache_residency(cache, outputs, 1000)

    # 1000 tokens of capacity, 200 already resident in the dummy outputs.
    assert cache["tmp_residency"].shape == (800, 16)
    assert cache["tmp_residency"].dtype == torch.bfloat16
    assert cache_bytes == 1000 * 16 * 2


def test_residency_reservation_is_a_noop_when_the_batch_already_fills_the_cache():
    cache: dict[str, torch.Tensor] = {}
    outputs = _dummy_outputs(num_items=2, tokens=100)

    cache_bytes = reserve_encoder_cache_residency(cache, outputs, 200)

    assert cache == {}
    assert cache_bytes == 200 * 16 * 2


def test_residency_reservation_tolerates_no_dummy_outputs():
    cache: dict[str, torch.Tensor] = {}
    assert reserve_encoder_cache_residency(cache, [], 1000) == 0
    assert cache == {}


def test_gather_attaches_batch_placement():
    """Each gathered embedding carries the batch positions it fills, so Omni
    models can rebuild per-modality masks without reading input_ids. Covers an
    audio-in-video span (shared by both items, split by is_embed) of a second,
    chunked request."""
    pattern = ["v", "v", "a", "v", "a", "a", "v", "a"]
    span_features = [
        MultiModalFeatureSpec(
            data=None,
            modality=modality,
            identifier=modality,
            mm_position=PlaceholderRange(
                offset=2,
                length=len(pattern),
                is_embed=torch.tensor([m == modality[0] for m in pattern]),
            ),
        )
        for modality in ("video", "audio")
    ]
    image = _feature("image", offset=0, length=4)
    cache = EncoderCache()
    cache.mm_features["req0"] = [image]
    cache.mm_features["req1"] = span_features
    cache.encoder_outputs["image"] = torch.zeros(4, HIDDEN)
    for f in span_features:
        cache.encoder_outputs[f.identifier] = torch.zeros(4, HIDDEN)
    runner = EncoderRunner(
        model=None,
        max_num_tokens=64,
        hidden_size=HIDDEN,
        encoder_cache=cache,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    # req0 schedules 3 image tokens; req1 resumes at token 5 (span index 3).
    mm_embeds, is_mm_embed = runner.gather_mm_embeddings(
        req_ids=["req0", "req1"],
        total_num_scheduled_tokens=8,
        num_scheduled_tokens=np.array([3, 5]),
        query_start_loc=np.array([0, 3]),
        prefill_lens=np.array([1000, 1000]),
        num_computed_tokens=np.array([0, 5]),
    )

    masks = get_mm_embedding_modality_masks(mm_embeds, is_mm_embed)
    assert masks is not None
    batch = ["i"] * 3 + pattern[3:]
    for modality, mask in masks.items():
        assert mask.tolist() == [m == modality[0] for m in batch], modality
    assert sum(int(m.sum()) for m in masks.values()) == int(is_mm_embed.sum())
    for embeds, mask in zip(
        mm_embeds, (masks["image"], masks["video"], masks["audio"])
    ):
        assert embeds.shape[0] == int(mask.sum())


class _CPUMockGraph:
    """CPU stand-in for `torch.cuda.CUDAGraph` that replays the tower forward."""

    def __init__(self, tower, values, output_buffer):
        self._tower = tower
        self._values = values
        self._output_buffer = output_buffer

    def replay(self) -> None:
        out = self._tower.encoder_cudagraph_forward({**self._values})
        self._output_buffer.copy_(out)


class _SimpleCPUTower(SupportsEncoderCudaGraph):
    """Minimal CPU tower implementing `SupportsEncoderCudaGraph`."""

    def __init__(
        self,
        modalities: list[str],
        scale: float,
        min_budget: int = 4,
        max_budget: int = 16,
    ):
        self._modalities = modalities
        self._scale = scale
        self._min_budget = min_budget
        self._max_budget = max_budget

    @staticmethod
    def _values_key(mm_kwargs: dict) -> str:
        for key in ("audio_values", "pixel_values", "pixel_values_videos"):
            if key in mm_kwargs:
                return key
        raise KeyError(f"Unexpected mm_kwargs keys: {list(mm_kwargs)}")

    def get_encoder_cudagraph_config(self):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphConfig

        return EncoderCudaGraphConfig(
            modalities=list(self._modalities),
            buffer_keys=["inputs"],
            out_hidden_size=HIDDEN,
        )

    def get_max_frames_per_video(self) -> int:
        return 1

    def get_encoder_cudagraph_budget_range(self, vllm_config):
        return (self._min_budget, self._max_budget)

    def get_encoder_cudagraph_item_specs(self, mm_kwargs):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

        lengths = mm_kwargs["lengths"].tolist()
        return [EncoderItemSpec(input_size=n, output_tokens=n) for n in lengths]

    def select_encoder_cudagraph_items(self, mm_kwargs, indices):
        key = self._values_key(mm_kwargs)
        values = mm_kwargs[key]
        lengths = mm_kwargs["lengths"]
        offsets = [0]
        for n in lengths.tolist():
            offsets.append(offsets[-1] + n)
        if not indices:
            return {key: values[:0], "lengths": lengths[:0]}
        selected = torch.cat([values[offsets[i] : offsets[i + 1]] for i in indices])
        return {key: selected, "lengths": lengths[indices]}

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget,
        max_batch_size,
        max_frames_per_batch,
        device,
        dtype,
        path="default",
        axis_keys=None,
    ):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphCaptureInputs

        return EncoderCudaGraphCaptureInputs(
            values={"inputs": torch.zeros(token_budget, HIDDEN, dtype=dtype)}
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs,
        max_batch_size,
        max_frames_per_batch,
        path="default",
    ):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphReplayBuffers

        key = self._values_key(mm_kwargs)
        return EncoderCudaGraphReplayBuffers(values={"inputs": mm_kwargs[key]})

    def encoder_cudagraph_forward(self, values, path="default"):
        return values["inputs"] * self._scale

    def encoder_eager_forward(self, mm_kwargs, path="default"):
        key = self._values_key(mm_kwargs)
        return mm_kwargs[key] * self._scale


class _FakeMultiTowerModel(torch.nn.Module):
    """Multi-tower host model implementing `SupportsMultiTowerEncoderCudaGraph`."""

    supports_multi_tower_encoder_cudagraph = True

    def __init__(self, towers: list[_SimpleCPUTower]):
        super().__init__()
        self._towers = towers
        self.eager_calls: list[list[str]] = []

    def get_encoder_cudagraph_towers(self):
        return tuple(self._towers)

    def embed_multimodal(self, **mm_kwargs):
        self.eager_calls.append(sorted(mm_kwargs.keys()))
        for key in ("image_embeds", "video_embeds", "audio_embeds"):
            if key in mm_kwargs:
                tensor = mm_kwargs[key]
                return [tensor[i] for i in range(tensor.shape[0])]
        key = _SimpleCPUTower._values_key(mm_kwargs)
        scale = 10.0 if key == "audio_values" else 20.0
        lengths = mm_kwargs["lengths"].tolist()
        return list((mm_kwargs[key] * scale).split(lengths))


def _cpu_vllm_config(
    *,
    enabled: bool = True,
    enforce_eager: bool = False,
    token_budgets: list[int] | None = None,
):
    mm_cfg = SimpleNamespace(
        mm_encoder_tp_mode="replicate",
        get_limit_per_prompt=lambda modality: 0 if modality == "video" else 16,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            enforce_eager=enforce_eager,
            dtype=torch.float32,
            multimodal_config=mm_cfg,
            get_inputs_embeds_size=lambda: HIDDEN,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=64),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            cudagraph_mm_encoder=enabled,
            encoder_cudagraph_token_budgets=token_budgets or [4, 8],
            encoder_cudagraph_max_vision_items_per_batch=4,
            encoder_cudagraph_max_frames_per_batch=None,
            encoder_cudagraph_max_token_budget=8,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        observability_config=None,
    )


def _capture_multi_tower_on_cpu(multi_mgr) -> None:
    """Populate real `BudgetGraphMetadata` entries on CPU for unit tests."""
    from vllm.v1.worker.encoder_cudagraph import BudgetGraphMetadata

    pool = object()
    multi_mgr.graph_pool = pool
    for mgr in multi_mgr.managers:
        mgr.graph_pool = pool
        graph_set = mgr._get_graph_set("default")
        for budget in sorted(mgr.token_budgets, reverse=True):
            inputs = mgr.model.prepare_encoder_cudagraph_capture_inputs(
                budget, mgr.max_batch_size, 0, torch.device("cpu"), torch.float32
            )
            values = inputs.values
            out_buf = torch.empty(budget, HIDDEN, dtype=torch.float32)
            graph_set[budget] = BudgetGraphMetadata(
                token_budget=budget,
                max_batch_size=mgr.max_batch_size,
                max_frames_per_batch=0,
                graph=_CPUMockGraph(mgr.model, values, out_buf),
                input_buffers=values,
                output_buffer=out_buf,
            )


def _mm_item(key: str, tensor: torch.Tensor) -> MultiModalKwargsItem:
    from vllm.multimodal.inputs import MultiModalBatchedField, MultiModalFlatField

    return MultiModalKwargsItem(
        {
            key: MultiModalFieldElem(
                data=tensor, field=MultiModalFlatField(slices=[slice(0, len(tensor))])
            ),
            "lengths": MultiModalFieldElem(
                data=torch.tensor(len(tensor), dtype=torch.long),
                field=MultiModalBatchedField(),
            ),
        }
    )


@pytest.mark.parametrize(
    "enabled,enforce_eager,expected",
    [
        (True, False, True),
        (False, False, False),
        (True, True, False),
    ],
)
def test_multi_tower_model_state_configuration(enabled, enforce_eager, expected):
    """ModelState wires `MultiTowerEncoderCudaGraphManager` for multi-tower models."""
    from vllm.v1.worker.encoder_cudagraph import MultiTowerEncoderCudaGraphManager

    audio_tower = _SimpleCPUTower(["audio"], scale=2.0)
    vision_tower = _SimpleCPUTower(["image", "video"], scale=3.0)
    model = _FakeMultiTowerModel([audio_tower, vision_tower, vision_tower])
    config = _cpu_vllm_config(enabled=enabled, enforce_eager=enforce_eager)
    state = _model_state(EncoderCache())

    ModelState.__init__(state, config, model, state.encoder_cache, state.device)

    assert state.encoder_runner.has_cudagraph() is expected
    if expected:
        mgr = state.encoder_runner.cudagraph_manager
        assert isinstance(mgr, MultiTowerEncoderCudaGraphManager)
        assert len(mgr.managers) == 2
        assert mgr.get_tower_manager("image") is mgr.get_tower_manager("video")
        assert mgr.get_tower_manager("audio") is not mgr.get_tower_manager("image")


def test_multi_tower_execute_mixed_modalities_preserves_order():
    """Mixed audio/image/video batches route per tower and preserve input order."""
    from vllm.v1.worker.encoder_cudagraph import MultiTowerEncoderCudaGraphManager

    audio_tower = _SimpleCPUTower(["audio"], scale=2.0)
    vision_tower = _SimpleCPUTower(["image", "video"], scale=3.0)
    model = _FakeMultiTowerModel([audio_tower, vision_tower])
    multi_mgr = MultiTowerEncoderCudaGraphManager(
        vllm_config=_cpu_vllm_config(),
        device=torch.device("cpu"),
        dtype=torch.float32,
        towers=model.get_encoder_cudagraph_towers(),
    )
    _capture_multi_tower_on_cpu(multi_mgr)

    runner = EncoderRunner(
        model=model,
        max_num_tokens=64,
        hidden_size=HIDDEN,
        encoder_cache=EncoderCache(),
        dtype=torch.float32,
        device=torch.device("cpu"),
        cudagraph_manager=multi_mgr,
    )

    v0 = torch.full((3, HIDDEN), 1.0)
    a0 = torch.full((2, HIDDEN), 2.0)
    i0 = torch.full((2, HIDDEN), 3.0)
    a1 = torch.full((4, HIDDEN), 4.0)
    mm_kwargs = [
        ("video", _mm_item("pixel_values_videos", v0)),
        ("audio", _mm_item("audio_values", a0)),
        ("image", _mm_item("pixel_values", i0)),
        ("audio", _mm_item("audio_values", a1)),
    ]

    outputs = runner.execute_mm_encoder(mm_kwargs)

    assert model.eager_calls == []
    assert [o.shape[0] for o in outputs] == [3, 2, 2, 4]
    torch.testing.assert_close(outputs[0], v0 * 3.0)
    torch.testing.assert_close(outputs[1], a0 * 2.0)
    torch.testing.assert_close(outputs[2], i0 * 3.0)
    torch.testing.assert_close(outputs[3], a1 * 2.0)

    audio_mgr = multi_mgr.get_tower_manager("audio")
    vision_mgr = multi_mgr.get_tower_manager("image")
    assert audio_mgr is not None and vision_mgr is not None
    assert audio_mgr.graph_hits == 2
    assert vision_mgr.graph_hits == 2
    assert multi_mgr.graph_hits == 4
    assert multi_mgr.graph_misses == 0


def test_multi_tower_partial_fallback_for_inactive_and_uncaptured_towers():
    """An inactive or uncaptured tower falls back to eager while the other hits."""
    from vllm.v1.worker.encoder_cudagraph import MultiTowerEncoderCudaGraphManager

    inactive_audio = _SimpleCPUTower([], scale=2.0)
    vision_tower = _SimpleCPUTower(["image", "video"], scale=3.0)
    model = _FakeMultiTowerModel([inactive_audio, vision_tower])
    multi_mgr = MultiTowerEncoderCudaGraphManager(
        vllm_config=_cpu_vllm_config(),
        device=torch.device("cpu"),
        dtype=torch.float32,
        towers=model.get_encoder_cudagraph_towers(),
    )
    _capture_multi_tower_on_cpu(multi_mgr)

    runner = EncoderRunner(
        model=model,
        max_num_tokens=64,
        hidden_size=HIDDEN,
        encoder_cache=EncoderCache(),
        dtype=torch.float32,
        device=torch.device("cpu"),
        cudagraph_manager=multi_mgr,
    )

    a0 = torch.full((2, HIDDEN), 5.0)
    i0 = torch.full((3, HIDDEN), 6.0)
    outputs = runner.execute_mm_encoder(
        [
            ("audio", _mm_item("audio_values", a0)),
            ("image", _mm_item("pixel_values", i0)),
        ]
    )

    assert len(model.eager_calls) == 1
    torch.testing.assert_close(outputs[0], a0 * 10.0)
    torch.testing.assert_close(outputs[1], i0 * 3.0)
    assert multi_mgr.graph_hits == 1

    # Also verify uncaptured audio alongside captured vision.
    active_audio = _SimpleCPUTower(["audio"], scale=2.0)
    model2 = _FakeMultiTowerModel([active_audio, vision_tower])
    multi_mgr2 = MultiTowerEncoderCudaGraphManager(
        vllm_config=_cpu_vllm_config(),
        device=torch.device("cpu"),
        dtype=torch.float32,
        towers=model2.get_encoder_cudagraph_towers(),
    )
    _capture_multi_tower_on_cpu(multi_mgr2)
    audio_mgr = multi_mgr2.get_tower_manager("audio")
    assert audio_mgr is not None
    audio_mgr.clear()

    runner2 = EncoderRunner(
        model=model2,
        max_num_tokens=64,
        hidden_size=HIDDEN,
        encoder_cache=EncoderCache(),
        dtype=torch.float32,
        device=torch.device("cpu"),
        cudagraph_manager=multi_mgr2,
    )
    outputs2 = runner2.execute_mm_encoder(
        [
            ("image", _mm_item("pixel_values", i0)),
            ("audio", _mm_item("audio_values", a0)),
        ]
    )
    assert len(model2.eager_calls) == 1
    torch.testing.assert_close(outputs2[0], i0 * 3.0)
    torch.testing.assert_close(outputs2[1], a0 * 10.0)
    assert multi_mgr2.graph_hits == 1


def test_multi_tower_partial_fallback_over_budget_and_precomputed_embeds():
    """Over-budget batches and `*_embeds` fall back per batch without blocking peers."""
    from vllm.multimodal.inputs import MultiModalBatchedField
    from vllm.v1.worker.encoder_cudagraph import MultiTowerEncoderCudaGraphManager

    audio_tower = _SimpleCPUTower(["audio"], scale=2.0)
    vision_tower = _SimpleCPUTower(["image", "video"], scale=3.0)
    model = _FakeMultiTowerModel([audio_tower, vision_tower])
    multi_mgr = MultiTowerEncoderCudaGraphManager(
        vllm_config=_cpu_vllm_config(token_budgets=[4, 8]),
        device=torch.device("cpu"),
        dtype=torch.float32,
        towers=model.get_encoder_cudagraph_towers(),
    )
    _capture_multi_tower_on_cpu(multi_mgr)

    runner = EncoderRunner(
        model=model,
        max_num_tokens=64,
        hidden_size=HIDDEN,
        encoder_cache=EncoderCache(),
        dtype=torch.float32,
        device=torch.device("cpu"),
        cudagraph_manager=multi_mgr,
    )

    # Video has 12 tokens (> max budget 8) -> eager fallback inside vision tower.
    # Audio has 4 tokens (<= 8) -> hits audio graph.
    v_big = torch.full((12, HIDDEN), 1.5)
    a_ok = torch.full((4, HIDDEN), 2.5)
    img_embed = torch.full((2, HIDDEN), 7.0)
    embed_item = MultiModalKwargsItem(
        {
            "image_embeds": MultiModalFieldElem(
                data=img_embed, field=MultiModalBatchedField()
            )
        }
    )

    outputs = runner.execute_mm_encoder(
        [
            ("video", _mm_item("pixel_values_videos", v_big)),
            ("image", embed_item),
            ("audio", _mm_item("audio_values", a_ok)),
        ]
    )

    assert len(outputs) == 3
    torch.testing.assert_close(outputs[0], v_big * 3.0)
    torch.testing.assert_close(outputs[1], img_embed)
    torch.testing.assert_close(outputs[2], a_ok * 2.0)
    assert model.eager_calls == [["image_embeds"]]

    audio_mgr = multi_mgr.get_tower_manager("audio")
    vision_mgr = multi_mgr.get_tower_manager("video")
    assert audio_mgr is not None and vision_mgr is not None
    assert audio_mgr.graph_hits == 1
    assert audio_mgr.graph_misses == 0
    assert vision_mgr.graph_hits == 0
    assert vision_mgr.graph_misses == 1

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and GPU tests for Qwen3-Omni dual-tower encoder CUDA graphs."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn as nn
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
    Qwen3OmniMoeTextConfig,
    Qwen3OmniMoeThinkerConfig,
    Qwen3OmniMoeVisionEncoderConfig,
)

from vllm.config import (
    CompilationConfig,
    MultiModalConfig,
    ParallelConfig,
    SchedulerConfig,
)
from vllm.model_executor.layers.attention.mm_encoder_attention import (
    MMEncoderAttention,
    _pad_flashinfer_cu_seqlens_buffer,
)
from vllm.model_executor.layers.fusion.mm_input_norm import (
    FusedMMInputNorm,
    IdentityInputNorm,
)
from vllm.model_executor.models.clef_omni import ClefOmniForJointSchema
from vllm.model_executor.models.interfaces import (
    SupportsEncoderCudaGraph,
    SupportsMultiTowerEncoderCudaGraph,
)
from vllm.model_executor.models.qwen3_omni_moe_thinker import (
    Qwen3Omni_VisionTransformer,
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeThinkerForConditionalGeneration,
    Qwen3OmniMoeThinkerProcessingInfo,
    _get_feat_extract_output_lengths,
)
from vllm.model_executor.models.utils import StageMissingLayer
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalFieldElem,
    MultiModalKwargsItem,
)
from vllm.multimodal.utils import set_mm_embedding_modality
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.encoder_cudagraph import MultiTowerEncoderCudaGraphManager
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner

_AUDIO_MEL_BINS = 128
_OUT_DIM = 96
_PATCH_SIZE = 4
_TEMPORAL_PATCH_SIZE = 2
_SPATIAL_MERGE = 2
_IN_CHANNELS = 3
_FLAT_PATCH_DIM = _IN_CHANNELS * _TEMPORAL_PATCH_SIZE * _PATCH_SIZE * _PATCH_SIZE
_IMAGE_TOKEN_ID = 151655
_VIDEO_TOKEN_ID = 151656
_AUDIO_TOKEN_ID = 151675


def _build_small_thinker(
    device: torch.device,
    dtype: torch.dtype,
    *,
    limit_per_prompt: dict[str, int] | None = None,
    apply_vit_abs_pos_embed: bool = True,
    deepstack_visual_indexes: list[int] | None = None,
    use_fused_input_norm: bool = False,
    missing_audio: bool = False,
    missing_visual: bool = False,
    max_model_len: int = 2048,
) -> Qwen3OmniMoeThinkerForConditionalGeneration:
    """Construct a small real Qwen3-Omni thinker with seeded 2-layer towers."""
    if deepstack_visual_indexes is None:
        deepstack_visual_indexes = [0, 1]

    audio_config = Qwen3OmniMoeAudioEncoderConfig(
        num_mel_bins=_AUDIO_MEL_BINS,
        d_model=128,
        encoder_layers=2,
        encoder_attention_heads=2,
        encoder_ffn_dim=256,
        downsample_hidden_size=32,
        output_dim=_OUT_DIM,
    )
    # head_dim = 288 // 4 = 72 matches Qwen3-Omni's real vision head dimension.
    vision_config = Qwen3OmniMoeVisionEncoderConfig(
        depth=2,
        hidden_size=288,
        intermediate_size=256,
        num_heads=4,
        in_channels=_IN_CHANNELS,
        patch_size=_PATCH_SIZE,
        spatial_merge_size=_SPATIAL_MERGE,
        temporal_patch_size=_TEMPORAL_PATCH_SIZE,
        out_hidden_size=_OUT_DIM,
        num_position_embeddings=16,
        deepstack_visual_indexes=deepstack_visual_indexes,
    )
    vision_config.image_size = 4 * _PATCH_SIZE
    vision_config.apply_vit_abs_pos_embed = apply_vit_abs_pos_embed

    text_config = Qwen3OmniMoeTextConfig(
        hidden_size=_OUT_DIM,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    thinker_config = Qwen3OmniMoeThinkerConfig(
        audio_config=audio_config.to_dict(),
        vision_config=vision_config.to_dict(),
        text_config=text_config.to_dict(),
        image_token_id=_IMAGE_TOKEN_ID,
        video_token_id=_VIDEO_TOKEN_ID,
        audio_token_id=_AUDIO_TOKEN_ID,
    )
    thinker_config.vision_config.image_size = vision_config.image_size
    thinker_config.vision_config.apply_vit_abs_pos_embed = apply_vit_abs_pos_embed
    thinker_config.vision_config.deepstack_visual_indexes = deepstack_visual_indexes

    mm_config = MultiModalConfig(
        limit_per_prompt=limit_per_prompt or {},
        mm_device_do_normalize=use_fused_input_norm,
    )

    torch.manual_seed(0)
    with set_default_torch_dtype(dtype), torch.device(device):
        if missing_audio:
            audio_tower: nn.Module = StageMissingLayer("audio_tower")
        else:
            audio_tower = Qwen3OmniMoeAudioEncoder(thinker_config.audio_config)
            audio_tower.requires_grad_(False)
            for param in audio_tower.parameters():
                param.normal_(0.0, 0.05)
            audio_tower.eval()

        if missing_visual:
            visual: nn.Module = StageMissingLayer("vision_tower")
        else:
            input_norm: nn.Module = (
                FusedMMInputNorm(
                    image_mean=[0.5, 0.5, 0.5],
                    image_std=[0.5, 0.5, 0.5],
                    rescale_factor=1.0 / 255.0,
                )
                if use_fused_input_norm
                else IdentityInputNorm()
            )
            visual = Qwen3Omni_VisionTransformer(
                vision_config=thinker_config.vision_config,
                input_norm=input_norm,
            )
            visual.requires_grad_(False)
            for param in visual.parameters():
                param.normal_(0.0, 0.05)
            visual.eval()

    model = Qwen3OmniMoeThinkerForConditionalGeneration.__new__(
        Qwen3OmniMoeThinkerForConditionalGeneration  # type: ignore[type-abstract]
    )
    nn.Module.__init__(model)
    model.config = thinker_config
    model.multimodal_config = mm_config
    model.model_config = cast(
        Any,
        SimpleNamespace(
            max_model_len=max_model_len,
            multimodal_config=mm_config,
            hf_config=thinker_config,
        ),
    )
    model.vllm_config = cast(Any, None)
    model.audio_tower = cast(Any, audio_tower)
    model.visual = cast(Any, visual)

    ds_indexes = thinker_config.vision_config.deepstack_visual_indexes
    model.use_deepstack = bool(ds_indexes) and not isinstance(visual, StageMissingLayer)
    model.deepstack_num_level = (
        len(ds_indexes) if model.use_deepstack and ds_indexes is not None else 0
    )
    model.visual_dim = thinker_config.vision_config.out_hidden_size
    model.multiscale_dim = model.visual_dim * model.deepstack_num_level
    if model.use_deepstack:
        model.deepstack_input_embeds = [
            torch.zeros(max_model_len, _OUT_DIM, device=device, dtype=dtype)
            for _ in range(model.deepstack_num_level)
        ]
        model.deepstack_input_embeds_num_tokens = 0
    return model


def _build_vllm_config(
    model: Qwen3OmniMoeThinkerForConditionalGeneration,
    *,
    token_budgets: list[int] | None = None,
    max_items: int = 0,
    max_frames: int | None = None,
    max_token_budget: int | None = 512,
    max_num_batched_tokens: int = 2048,
) -> Any:
    comp_config = CompilationConfig(
        cudagraph_mm_encoder=True,
        encoder_cudagraph_token_budgets=token_budgets or [],
        encoder_cudagraph_max_vision_items_per_batch=max_items,
        encoder_cudagraph_max_frames_per_batch=max_frames,
        encoder_cudagraph_max_token_budget=max_token_budget,
    )
    sched_config = SchedulerConfig(
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=8,
        max_model_len=model.model_config.max_model_len,
        is_encoder_decoder=False,
    )
    vllm_config = SimpleNamespace(
        compilation_config=comp_config,
        model_config=model.model_config,
        parallel_config=ParallelConfig(tensor_parallel_size=1),
        scheduler_config=sched_config,
    )
    model.vllm_config = cast(Any, vllm_config)
    return vllm_config


def _patch_processing_info(monkeypatch, max_frames: int = 16) -> None:
    """Avoid HF Hub downloads when querying max_frames_per_video."""

    class _StubProcessingInfo(Qwen3OmniMoeThinkerProcessingInfo):
        def __init__(self) -> None:
            pass

        def get_num_frames_with_most_features(
            self,
            seq_len: int,
            num_videos: int,
            max_frames_per_video: int | None = None,
        ) -> int:
            return (
                min(max_frames, max_frames_per_video)
                if max_frames_per_video is not None
                else max_frames
            )

    monkeypatch.setattr(
        MULTIMODAL_REGISTRY,
        "get_processing_info",
        lambda _model_config: _StubProcessingInfo(),
    )


def _make_audio_item(
    feature_len: int,
    dtype: torch.dtype,
    *,
    seed: int = 0,
) -> tuple[str, MultiModalKwargsItem]:
    gen = torch.Generator().manual_seed(seed)
    features = torch.randn(_AUDIO_MEL_BINS, feature_len, generator=gen, dtype=dtype)
    lengths = torch.tensor(feature_len, dtype=torch.long)
    mask = torch.ones(feature_len, dtype=torch.long)
    item = MultiModalKwargsItem(
        {
            "input_audio_features": MultiModalFieldElem(
                features,
                MultiModalFieldConfig.flat_from_sizes(
                    "audio", torch.tensor([feature_len]), dim=1
                ).field,
            ),
            "audio_feature_lengths": MultiModalFieldElem(
                lengths,
                MultiModalFieldConfig.batched("audio", keep_on_cpu=True).field,
            ),
            "feature_attention_mask": MultiModalFieldElem(
                mask,
                MultiModalFieldConfig.batched("audio", keep_on_cpu=True).field,
            ),
        }
    )
    return ("audio", item)


def _make_vision_item(
    modality: str,
    grid_thw: list[int],
    dtype: torch.dtype,
    *,
    uint8_pixels: bool = False,
    use_audio_in_video: bool = False,
    seed: int = 0,
) -> tuple[str, MultiModalKwargsItem]:
    t, h, w = grid_thw
    num_patches = t * h * w
    gen = torch.Generator().manual_seed(seed)
    if uint8_pixels:
        pixels = torch.randint(
            0, 256, (num_patches, _FLAT_PATCH_DIM), generator=gen
        ).to(torch.uint8)
    else:
        pixels = torch.randn(num_patches, _FLAT_PATCH_DIM, generator=gen, dtype=dtype)
    grid_tensor = torch.tensor(grid_thw, dtype=torch.long)
    pv_key = "pixel_values" if modality == "image" else "pixel_values_videos"
    grid_key = f"{modality}_grid_thw"

    elems: dict[str, MultiModalFieldElem] = {
        pv_key: MultiModalFieldElem(
            pixels,
            MultiModalFieldConfig.flat_from_sizes(
                modality, torch.tensor([num_patches])
            ).field,
        ),
        grid_key: MultiModalFieldElem(
            grid_tensor,
            MultiModalFieldConfig.batched(modality, keep_on_cpu=True).field,
        ),
    }
    if modality == "video":
        elems["second_per_grid_ts"] = MultiModalFieldElem(
            torch.tensor(2.0),
            MultiModalFieldConfig.batched("video", keep_on_cpu=True).field,
        )
        elems["use_audio_in_video"] = MultiModalFieldElem(
            torch.tensor(use_audio_in_video),
            MultiModalFieldConfig.shared("video", 1, keep_on_cpu=True).field,
        )
    return (modality, MultiModalKwargsItem(elems))


class TestQwen3OmniDualTowerConfigAndGuards:
    """Host-side protocol, guard, and metadata parity checks (no GPU needed)."""

    def test_protocol_and_two_tower_adapters(self, dist_init, monkeypatch):
        _patch_processing_info(monkeypatch, max_frames=32)
        model = _build_small_thinker(torch.device("cpu"), torch.float32)
        model.audio_tower.attn_backend = AttentionBackendEnum.FLASH_ATTN
        model.visual.attn_backend = AttentionBackendEnum.FLASH_ATTN

        assert isinstance(model, SupportsMultiTowerEncoderCudaGraph)
        assert not isinstance(model, SupportsEncoderCudaGraph)
        clef = ClefOmniForJointSchema.__new__(
            ClefOmniForJointSchema  # type: ignore[type-abstract]
        )
        assert isinstance(clef, SupportsMultiTowerEncoderCudaGraph)
        assert not isinstance(clef, SupportsEncoderCudaGraph)

        towers = model.get_encoder_cudagraph_towers()
        assert len(towers) == 2
        audio_cfg = towers[0].get_encoder_cudagraph_config()
        vision_cfg = towers[1].get_encoder_cudagraph_config()

        assert audio_cfg.modalities == ["audio"]
        assert audio_cfg.out_hidden_size == _OUT_DIM
        assert audio_cfg.eager_fallback_fast_path is True

        assert vision_cfg.modalities == ["image", "video"]
        assert vision_cfg.out_hidden_size == _OUT_DIM * 3
        assert "pos_embeds" in vision_cfg.buffer_keys
        assert vision_cfg.max_frames_per_video == 32

    def test_partial_disabling_audio_zero(self, dist_init, monkeypatch):
        _patch_processing_info(monkeypatch, max_frames=16)
        model = _build_small_thinker(
            torch.device("cpu"),
            torch.float32,
            limit_per_prompt={"audio": 0},
            missing_audio=True,
        )
        model.visual.attn_backend = AttentionBackendEnum.FLASH_ATTN
        vllm_config = _build_vllm_config(model, token_budgets=[128, 256], max_items=4)

        mgr = MultiTowerEncoderCudaGraphManager(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            dtype=torch.float32,
            towers=model.get_encoder_cudagraph_towers(),
        )
        assert mgr.get_tower_manager("audio") is None
        assert mgr.get_tower_manager("image") is not None
        assert mgr.get_tower_manager("image") is mgr.get_tower_manager("video")
        assert len(mgr.managers) == 1
        assert mgr.get_num_graphs_to_capture() == 2

    def test_partial_disabling_vision_zero(self, dist_init, monkeypatch):
        _patch_processing_info(monkeypatch, max_frames=16)
        model = _build_small_thinker(
            torch.device("cpu"),
            torch.float32,
            limit_per_prompt={"image": 0, "video": 0},
            missing_visual=True,
        )
        model.audio_tower.attn_backend = AttentionBackendEnum.FLASH_ATTN
        vllm_config = _build_vllm_config(model, token_budgets=[104, 256], max_items=4)

        mgr = MultiTowerEncoderCudaGraphManager(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            dtype=torch.float32,
            towers=model.get_encoder_cudagraph_towers(),
        )
        assert mgr.get_tower_manager("audio") is not None
        assert mgr.get_tower_manager("image") is None
        assert mgr.get_tower_manager("video") is None
        assert len(mgr.managers) == 1
        assert mgr.get_num_graphs_to_capture() == 2

    def test_torch_sdpa_disables_both_towers(self, dist_init, monkeypatch):
        _patch_processing_info(monkeypatch)
        model = _build_small_thinker(torch.device("cpu"), torch.float32)
        model.audio_tower.attn_backend = AttentionBackendEnum.TORCH_SDPA
        model.visual.attn_backend = AttentionBackendEnum.TORCH_SDPA
        vllm_config = _build_vllm_config(model, token_budgets=[128], max_items=2)

        mgr = MultiTowerEncoderCudaGraphManager(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            dtype=torch.float32,
            towers=model.get_encoder_cudagraph_towers(),
        )
        assert len(mgr.managers) == 0
        assert mgr.get_num_graphs_to_capture() == 0

    def test_flashinfer_asymmetric_vision_graph_audio_eager(
        self, dist_init, monkeypatch
    ):
        _patch_processing_info(monkeypatch, max_frames=16)
        model = _build_small_thinker(torch.device("cpu"), torch.float32)
        model.audio_tower.attn_backend = AttentionBackendEnum.FLASHINFER
        model.visual.attn_backend = AttentionBackendEnum.FLASHINFER
        vllm_config = _build_vllm_config(model, token_budgets=[128, 256], max_items=4)

        audio_adapter, vision_adapter = model.get_encoder_cudagraph_towers()
        assert audio_adapter.get_encoder_cudagraph_config().modalities == []

        vision_cfg = vision_adapter.get_encoder_cudagraph_config()
        assert vision_cfg.modalities == ["image", "video"]
        assert (
            vision_cfg.padding_logics["cu_seqlens"] is _pad_flashinfer_cu_seqlens_buffer
        )

        # Verify FlashInfer replay cu_seqlens padding matches capture-sized metadata.
        capture_meta = model.visual.prepare_encoder_metadata(
            [[1, 4, 4]] * 16,
            max_frames_per_batch=16,
            device=torch.device("cpu"),
        )
        replay_meta = model.visual.prepare_encoder_metadata(
            [[1, 4, 4], [1, 4, 8]],
            max_batch_size=2,
            device=torch.device("cpu"),
        )
        expected_meta = model.visual.prepare_encoder_metadata(
            [[1, 4, 4], [1, 4, 8]],
            max_frames_per_batch=16,
            device=torch.device("cpu"),
        )
        assert capture_meta["sequence_lengths"] is not None
        assert replay_meta["sequence_lengths"] is not None
        assert capture_meta["cu_seqlens"] is not None
        assert replay_meta["cu_seqlens"] is not None
        assert expected_meta["cu_seqlens"] is not None

        buf = torch.full_like(capture_meta["cu_seqlens"], -1)
        MMEncoderAttention.get_cu_seqlens_padding_logics(
            AttentionBackendEnum.FLASHINFER, "cu_seqlens"
        )["cu_seqlens"](buf, replay_meta["cu_seqlens"])
        assert torch.equal(buf, expected_meta["cu_seqlens"])

        mgr = MultiTowerEncoderCudaGraphManager(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            dtype=torch.float32,
            towers=model.get_encoder_cudagraph_towers(),
        )
        assert mgr.get_tower_manager("audio") is None
        assert mgr.get_tower_manager("image") is not None
        assert mgr.get_tower_manager("video") is mgr.get_tower_manager("image")

    def test_dynamic_fp8_disables_vision_cudagraph(self, dist_init, monkeypatch):
        _patch_processing_info(monkeypatch)
        model = _build_small_thinker(torch.device("cpu"), torch.float32)
        model.visual.attn_backend = AttentionBackendEnum.FLASHINFER
        model.visual.blocks[0].attn.attn._fp8_dynamic_scale = True

        _, vision_adapter = model.get_encoder_cudagraph_towers()
        assert vision_adapter.get_encoder_cudagraph_config().modalities == []

    def test_apply_vit_abs_pos_embed_false_metadata(self, dist_init, monkeypatch):
        _patch_processing_info(monkeypatch)
        model = _build_small_thinker(
            torch.device("cpu"),
            torch.float32,
            apply_vit_abs_pos_embed=False,
        )
        model.visual.attn_backend = AttentionBackendEnum.FLASH_ATTN
        _, vision_adapter = model.get_encoder_cudagraph_towers()
        cfg = vision_adapter.get_encoder_cudagraph_config()
        assert "pos_embeds" not in cfg.buffer_keys

        grid_thw = [[1, 4, 4], [2, 4, 4]]
        meta = model.visual.prepare_encoder_metadata(grid_thw)
        assert meta["pos_embeds"] is None
        assert meta["rotary_pos_emb_cos"] is not None
        assert meta["rotary_pos_emb_sin"] is not None
        assert meta["cu_seqlens"] is not None
        assert meta["cu_seqlens"].tolist() == [0, 16, 32, 48]

        # Cached rot_pos_emb matches for both list and Tensor grid_thw inputs.
        cos_list, sin_list = model.visual.rot_pos_emb(grid_thw)
        cos_tensor, sin_tensor = model.visual.rot_pos_emb(torch.tensor(grid_thw))
        torch.testing.assert_close(cos_list, cos_tensor, rtol=0, atol=0)
        torch.testing.assert_close(sin_list, sin_tensor, rtol=0, atol=0)

    def test_vision_out_hidden_size_without_deepstack(self, dist_init):
        model = _build_small_thinker(
            torch.device("cpu"),
            torch.float32,
            deepstack_visual_indexes=[],
        )
        assert model.visual.out_hidden_size == _OUT_DIM
        assert model.use_deepstack is False
        assert model.deepstack_num_level == 0

    def test_extra_profiled_modalities_includes_audio(self):
        info = Qwen3OmniMoeThinkerProcessingInfo.__new__(
            Qwen3OmniMoeThinkerProcessingInfo
        )
        assert tuple(info.get_extra_profiled_modalities(("video", "audio"))) == (
            "audio",
        )
        assert tuple(info.get_extra_profiled_modalities(("image", "video"))) == ()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
class TestQwen3OmniDualTowerCudaGraphGPU:
    """End-to-end GPU tests for Qwen3-Omni dual-tower capture, replay, and fallback."""

    def _make_runner_and_model(
        self,
        monkeypatch,
        *,
        token_budgets: list[int] | None = None,
        max_items: int = 4,
        max_frames: int = 16,
        apply_vit_abs_pos_embed: bool = True,
        use_fused_input_norm: bool = True,
    ) -> tuple[
        Qwen3OmniMoeThinkerForConditionalGeneration,
        MultiTowerEncoderCudaGraphManager,
        EncoderRunner,
    ]:
        _patch_processing_info(monkeypatch, max_frames=max_frames)
        device = torch.device("cuda", 0)
        dtype = torch.bfloat16
        model = _build_small_thinker(
            device,
            dtype,
            apply_vit_abs_pos_embed=apply_vit_abs_pos_embed,
            use_fused_input_norm=use_fused_input_norm,
        )
        vllm_config = _build_vllm_config(
            model,
            token_budgets=token_budgets or [104, 256],
            max_items=max_items,
            max_frames=max_frames,
        )
        mgr = MultiTowerEncoderCudaGraphManager(
            vllm_config=vllm_config,
            device=device,
            dtype=dtype,
            towers=model.get_encoder_cudagraph_towers(),
        )
        runner = EncoderRunner(
            model=model,
            max_num_tokens=2048,
            hidden_size=_OUT_DIM,
            encoder_cache=EncoderCache(),
            dtype=dtype,
            device=device,
            cudagraph_manager=mgr,
        )
        return model, mgr, runner

    def _eager_outputs(
        self,
        model: Qwen3OmniMoeThinkerForConditionalGeneration,
        items: list[tuple[str, MultiModalKwargsItem]],
    ) -> list[torch.Tensor]:
        eager_runner = EncoderRunner(
            model=model,
            max_num_tokens=2048,
            hidden_size=_OUT_DIM,
            encoder_cache=EncoderCache(),
            dtype=torch.bfloat16,
            device=torch.device("cuda", 0),
            cudagraph_manager=None,
        )
        return eager_runner.execute_mm_encoder(items)

    def test_coexistence_non_aliasing_and_audio_in_video_deepstack(
        self, dist_init, workspace_init, monkeypatch
    ):
        """Audio -> image -> audio -> video+audio shares one pool without aliasing,
        matches eager with DeepStack, and preserves audio-in-video embedding merge."""
        model, mgr, runner = self._make_runner_and_model(
            monkeypatch,
            token_budgets=[104, 256],
            max_items=4,
            max_frames=16,
            use_fused_input_norm=True,
        )
        runner.capture()
        assert mgr.is_captured()

        # 1. First audio replay (with FusedMMInputNorm active on the vision tower).
        audio_batch_1 = [
            _make_audio_item(300, torch.bfloat16, seed=1),
            _make_audio_item(150, torch.bfloat16, seed=2),
        ]
        audio_ref_1 = self._eager_outputs(model, audio_batch_1)
        audio_out_1 = runner.execute_mm_encoder(audio_batch_1)
        audio_snap_1 = [t.clone() for t in audio_out_1]
        for out, ref in zip(audio_out_1, audio_ref_1):
            torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)

        # 2. Image replay with raw uint8 pixels (FusedMMInputNorm on device).
        image_batch = [
            _make_vision_item(
                "image", [1, 4, 8], torch.bfloat16, uint8_pixels=True, seed=3
            ),
            _make_vision_item(
                "image", [1, 8, 8], torch.bfloat16, uint8_pixels=True, seed=4
            ),
        ]
        image_ref = self._eager_outputs(model, image_batch)
        image_out = runner.execute_mm_encoder(image_batch)
        for out, ref in zip(image_out, image_ref):
            assert out.shape[-1] == _OUT_DIM * 3
            torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)

        # 3. Second audio replay; verify first audio output was never aliased/mutated.
        audio_batch_2 = [_make_audio_item(500, torch.bfloat16, seed=5)]
        audio_ref_2 = self._eager_outputs(model, audio_batch_2)
        audio_out_2 = runner.execute_mm_encoder(audio_batch_2)
        for out, ref in zip(audio_out_2, audio_ref_2):
            torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
        for out, snap in zip(audio_out_1, audio_snap_1):
            torch.testing.assert_close(out, snap, rtol=0, atol=0)

        # 4. Same-step mixed video + audio batch (use_audio_in_video=True).
        # Grid [4, 4, 4] -> 4 * (4//2) * (4//2) = 16 video tokens; audio 100 -> 13 toks.
        mixed_batch = [
            _make_vision_item(
                "video",
                [4, 4, 4],
                torch.bfloat16,
                uint8_pixels=True,
                use_audio_in_video=True,
                seed=6,
            ),
            _make_audio_item(100, torch.bfloat16, seed=7),
        ]
        mixed_ref = self._eager_outputs(model, mixed_batch)
        mixed_out = runner.execute_mm_encoder(mixed_batch)

        assert len(mixed_out) == 2
        assert mixed_out[0].shape == (16, _OUT_DIM * 3)
        assert mixed_out[1].shape == (
            int(_get_feat_extract_output_lengths(100)),
            _OUT_DIM,
        )
        for out, ref in zip(mixed_out, mixed_ref):
            torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)

        # Verify per-tower hit counts.
        stats = mgr.get_cumulative_stats()
        assert stats["towers"]["audio"]["graph_hits"] == 4
        assert stats["towers"]["audio"]["graph_misses"] == 0
        assert stats["towers"]["image,video"]["graph_hits"] == 3
        assert stats["towers"]["image,video"]["graph_misses"] == 0

        # Verify interleaved audio-in-video embed_input_ids + DeepStack parity.
        device = torch.device("cuda", 0)
        tokens = (
            [1, 2]
            + [_VIDEO_TOKEN_ID] * 8
            + [_AUDIO_TOKEN_ID] * 6
            + [_VIDEO_TOKEN_ID] * 8
            + [_AUDIO_TOKEN_ID] * 7
            + [3]
        )
        input_ids = torch.tensor(tokens, device=device, dtype=torch.long)
        is_mm = (input_ids == _VIDEO_TOKEN_ID) | (input_ids == _AUDIO_TOKEN_ID)
        span = input_ids[2:31].cpu()

        class _StubLM(nn.Module):
            def embed_input_ids(self, ids: torch.Tensor) -> torch.Tensor:
                return torch.zeros(
                    ids.shape[0], _OUT_DIM, device=ids.device, dtype=torch.bfloat16
                )

        model.language_model = cast(Any, _StubLM())

        def _merge_and_snapshot(
            vid_emb: torch.Tensor, aud_emb: torch.Tensor
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            vid = set_mm_embedding_modality(
                vid_emb.clone(), "video", (2, 31, span == _VIDEO_TOKEN_ID)
            )
            aud = set_mm_embedding_modality(
                aud_emb.clone(), "audio", (2, 31, span == _AUDIO_TOKEN_ID)
            )
            merged = model.embed_input_ids(
                input_ids, [vid, aud], is_multimodal=is_mm.cpu()
            )
            ds = [buf[: len(tokens)].clone() for buf in model.deepstack_input_embeds]
            model._clear_deepstack_input_embeds(len(tokens))
            return merged, ds

        cg_merged, cg_ds = _merge_and_snapshot(mixed_out[0], mixed_out[1])
        ref_merged, ref_ds = _merge_and_snapshot(mixed_ref[0], mixed_ref[1])

        torch.testing.assert_close(cg_merged, ref_merged, rtol=1e-2, atol=1e-2)
        for cg_level, ref_level in zip(cg_ds, ref_ds):
            torch.testing.assert_close(cg_level, ref_level, rtol=1e-2, atol=1e-2)
            # Audio positions must receive zero DeepStack features.
            audio_mask = input_ids == _AUDIO_TOKEN_ID
            assert torch.equal(
                cg_level[audio_mask], torch.zeros_like(cg_level[audio_mask])
            )

    def test_over_budget_video_falls_back_while_audio_hits_graph(
        self, dist_init, workspace_init, monkeypatch
    ):
        model, mgr, runner = self._make_runner_and_model(
            monkeypatch,
            token_budgets=[104, 128],
            max_items=4,
            max_frames=16,
        )
        runner.capture()

        # Video [16, 8, 8] -> 16 * 4 * 4 = 256 tokens > 128 budget.
        mixed = [
            _make_vision_item(
                "video", [16, 8, 8], torch.bfloat16, uint8_pixels=True, seed=10
            ),
            _make_audio_item(200, torch.bfloat16, seed=11),
        ]
        ref = self._eager_outputs(model, mixed)
        out = runner.execute_mm_encoder(mixed)

        for actual, expected in zip(out, ref):
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

        stats = mgr.get_cumulative_stats()["towers"]
        assert stats["image,video"]["graph_misses"] == 1
        assert stats["image,video"]["graph_hits"] == 0
        assert stats["audio"]["graph_hits"] == 1
        assert stats["audio"]["graph_misses"] == 0

    def test_alternating_image_and_video_sizes_no_padding_bleed(
        self, dist_init, workspace_init, monkeypatch
    ):
        model, mgr, runner = self._make_runner_and_model(
            monkeypatch,
            token_budgets=[64, 256],
            max_items=4,
            max_frames=16,
        )
        runner.capture()

        batches = [
            [
                _make_vision_item(
                    "image", [1, 16, 16], torch.bfloat16, uint8_pixels=True, seed=20
                )
            ],  # 64 tokens
            [
                _make_vision_item(
                    "video", [2, 4, 4], torch.bfloat16, uint8_pixels=True, seed=21
                )
            ],  # 8 tokens
            [
                _make_vision_item(
                    "video", [8, 8, 8], torch.bfloat16, uint8_pixels=True, seed=22
                )
            ],  # 128 tokens
            [
                _make_vision_item(
                    "image", [1, 4, 4], torch.bfloat16, uint8_pixels=True, seed=23
                )
            ],  # 4 tokens
        ]
        for batch in batches:
            ref = self._eager_outputs(model, batch)
            out = runner.execute_mm_encoder(batch)
            for actual, expected in zip(out, ref):
                torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

        stats = mgr.get_cumulative_stats()["towers"]["image,video"]
        assert stats["graph_hits"] == 4
        assert stats["graph_misses"] == 0

    def test_capture_clear_recapture_and_no_duplicate_vision_capture(
        self, dist_init, workspace_init, monkeypatch
    ):
        budgets = [104, 256]
        model, mgr, runner = self._make_runner_and_model(
            monkeypatch,
            token_budgets=budgets,
            max_items=4,
            max_frames=16,
        )
        # 2 budgets for audio + 2 budgets for shared vision (NOT 2x for image+video).
        assert len(mgr.managers) == 2
        assert mgr.get_num_graphs_to_capture() == 2 * len(budgets)

        orig_prepare = model.visual.prepare_encoder_metadata
        vision_capture_calls = 0

        def _counting_prepare(*args, **kwargs):
            nonlocal vision_capture_calls
            vision_capture_calls += 1
            return orig_prepare(*args, **kwargs)

        monkeypatch.setattr(model.visual, "prepare_encoder_metadata", _counting_prepare)
        runner.capture()
        assert vision_capture_calls == len(budgets)
        monkeypatch.setattr(model.visual, "prepare_encoder_metadata", orig_prepare)
        assert mgr.is_captured()
        audio_mgr = mgr.get_tower_manager("audio")
        vision_mgr = mgr.get_tower_manager("image")
        assert audio_mgr is not None and vision_mgr is not None
        assert vision_mgr is mgr.get_tower_manager("video")
        assert audio_mgr.graph_pool is vision_mgr.graph_pool

        probe = [
            _make_audio_item(250, torch.bfloat16, seed=30),
            _make_vision_item(
                "image", [1, 8, 8], torch.bfloat16, uint8_pixels=True, seed=31
            ),
            _make_vision_item(
                "video", [4, 4, 4], torch.bfloat16, uint8_pixels=True, seed=32
            ),
        ]
        ref = self._eager_outputs(model, probe)
        out_first = runner.execute_mm_encoder(probe)
        for actual, expected in zip(out_first, ref):
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

        # Clear (simulating profiling teardown) and recapture into a fresh pool.
        runner.clear()
        assert not mgr.is_captured()
        assert not audio_mgr.is_captured()
        assert not vision_mgr.is_captured()

        runner.capture()
        assert mgr.is_captured()
        assert audio_mgr.graph_pool is vision_mgr.graph_pool
        out_second = runner.execute_mm_encoder(probe)
        for actual, expected in zip(out_second, ref):
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    def test_apply_vit_abs_pos_embed_false_gpu_replay(
        self, dist_init, workspace_init, monkeypatch
    ):
        model, mgr, runner = self._make_runner_and_model(
            monkeypatch,
            token_budgets=[104, 256],
            max_items=4,
            max_frames=16,
            apply_vit_abs_pos_embed=False,
            use_fused_input_norm=False,
        )
        runner.capture()

        batch = [
            _make_vision_item("image", [1, 8, 8], torch.bfloat16, seed=40),
            _make_vision_item("video", [4, 4, 4], torch.bfloat16, seed=41),
        ]
        ref = self._eager_outputs(model, batch)
        out = runner.execute_mm_encoder(batch)
        for actual, expected in zip(out, ref):
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
        assert mgr.get_cumulative_stats()["towers"]["image,video"]["graph_hits"] == 2

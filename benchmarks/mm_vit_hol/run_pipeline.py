# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Disk-aware producer-consumer download-while-testing pipeline for Issue #69844.

Designed for single-GPU cloud / Colab A100 / H100 / PRO 6000 instances where
models are downloaded online and disk capacity may be limited (~180-250 GiB):

  - Producer thread downloads models smallest-first via HuggingFace (or ModelScope)
    with automatic fallback, gating each download on available free disk space.
  - Consumer thread immediately benchmarks each model on the GPU as soon as it
    finishes downloading, overlapping large downloads (51-72 GiB) behind active
    GPU execution so GPU idle time approaches zero.
  - Automatically deletes finished temporary model directories when disk space is
    tight (--delete-after-run auto|always|never) and refreshes summary.md +
    cross_gpu_summary.md after every completed model.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from model_specs import MODEL_REGISTRY, ModelSpec, resolve_model_path
from run_suite import parse_models

HERE = Path(__file__).resolve().parent
SENTINEL = ".download_done"


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / (1024**3)


def expected_stage_files(spec: ModelSpec, stages: list[str], out_dir: Path) -> list[Path]:
    mdir = out_dir / spec.key
    files: list[Path] = []
    if "partA" in stages:
        files.append(mdir / "partA.json")
    if "partA_cg" in stages and spec.supports_encoder_cudagraph:
        files.append(mdir / "partA_cg_isolated.json")
    if "partB_img" in stages and (spec.supports_part_b_image or spec.supports_part_a_image):
        files.append(mdir / "partB_img.json")
    if "partB_vid" in stages and spec.supports_part_a_video:
        files.append(mdir / "partB_vid.json")
    return files


def model_already_done(spec: ModelSpec, stages: list[str], out_dir: Path) -> bool:
    files = expected_stage_files(spec, stages, out_dir)
    if not files:
        return True
    for fp in files:
        if not fp.is_file():
            return False
    return True


def _download_hf(spec: ModelSpec, dest: Path) -> None:
    if importlib.util.find_spec("hf_transfer") is not None:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from huggingface_hub import snapshot_download

    ignore = [
        "*.bin",
        "*.pth",
        "*.onnx",
        "*.msgpack",
        "*.h5",
        "original/*",
        "flax_model*",
        "tf_model*",
    ]
    snapshot_download(
        repo_id=spec.hf_repo,
        local_dir=str(dest),
        ignore_patterns=ignore,
    )


def _download_modelscope(spec: ModelSpec, dest: Path) -> None:
    from modelscope.hub.snapshot_download import snapshot_download as ms_download

    repo = spec.ms_repo or spec.hf_repo
    ms_download(model_id=repo, local_dir=str(dest))


def download_model(spec: ModelSpec, dest: Path, primary_source: str) -> str:
    dest.mkdir(parents=True, exist_ok=True)
    order = (
        ("hf", "modelscope")
        if primary_source == "hf"
        else ("modelscope", "hf")
    )
    last_err: Exception | None = None
    for src in order:
        try:
            print(
                f"[DL] Downloading {spec.key} ({spec.display_name}, ~{spec.est_size_gb:.0f} GiB) "
                f"via {src} -> {dest}",
                flush=True,
            )
            t0 = time.time()
            if src == "hf":
                _download_hf(spec, dest)
            else:
                _download_modelscope(spec, dest)
            dt = round(time.time() - t0, 1)
            (dest / SENTINEL).write_text(
                json.dumps({"source": src, "elapsed_s": dt}, indent=2) + "\n"
            )
            print(f"[DL] DONE {spec.key} via {src} in {dt}s", flush=True)
            return src
        except Exception as exc:
            last_err = exc
            print(
                f"[DL] WARN {spec.key} via {src} failed: {type(exc).__name__}: {exc}",
                flush=True,
            )
    raise RuntimeError(f"All download sources failed for {spec.key}: {last_err}")


def refresh_summaries(out_dir: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            str(HERE / "summarize.py"),
            str(out_dir),
            "--out",
            str(out_dir / "summary.md"),
        ],
        check=False,
    )
    results_root = HERE / "results"
    all_dirs = sorted(
        d
        for d in results_root.iterdir()
        if d.is_dir() and (d / "env_metadata.json").is_file()
    ) if results_root.is_dir() else []
    if len(all_dirs) >= 2:
        subprocess.run(
            [
                sys.executable,
                str(HERE / "summarize.py"),
                *[str(d) for d in all_dirs],
                "--out",
                str(results_root / "cross_gpu_summary.md"),
            ],
            check=False,
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pipelined download-while-testing runner for Issue #69844."
    )
    ap.add_argument(
        "--models",
        default="dc80g",
        help="Preset ('dc80g', 'dc80g_no38b', 'dc80g_30bmoe', 'large5', 'all') or comma list.",
    )
    ap.add_argument(
        "--stages",
        default="partA,partB_img,partB_vid",
        help="Default stages per model (partA_cg is additionally enabled for --cg-models).",
    )
    ap.add_argument(
        "--cg-models",
        default="qwen2_5_vl_7b,qwen3_vl_8b,qwen3_vl_30b_a3b",
        help="Subset of models to also run partA_cg (empty string to disable).",
    )
    ap.add_argument(
        "--source",
        choices=["hf", "modelscope"],
        default="hf",
        help="Primary download source (falls back to the other on failure).",
    )
    ap.add_argument(
        "--download-dir",
        type=Path,
        default=Path("/tmp/vllm_issue69844_models"),
        help="Directory where downloaded model checkpoints are stored.",
    )
    ap.add_argument(
        "--model-root",
        action="append",
        default=None,
        help="Existing local model directories to reuse before downloading.",
    )
    ap.add_argument(
        "--delete-after-run",
        choices=["auto", "always", "never"],
        default="auto",
        help="Delete downloaded weights after each model completes ('auto' enables when disk is tight).",
    )
    ap.add_argument(
        "--min-free-gb",
        type=float,
        default=12.0,
        help="Safety headroom (GiB) required above next model size before starting its download.",
    )
    ap.add_argument("--attention-backend", default="auto")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    models = parse_models(args.models)
    base_stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    cg_set = {s.strip() for s in args.cg_models.split(",") if s.strip()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.download_dir.mkdir(parents=True, exist_ok=True)

    # Filter out already-finished models if --skip-existing
    pending: list[tuple[str, list[str], str | None]] = []
    est_download_gb = 0.0
    for mkey in models:
        spec = MODEL_REGISTRY[mkey]
        m_stages = list(base_stages)
        if mkey in cg_set and "partA_cg" not in m_stages and spec.supports_encoder_cudagraph:
            m_stages.append("partA_cg")
        if args.skip_existing and model_already_done(spec, m_stages, args.out_dir):
            print(f"[PIPE] SKIP already completed model: {mkey}", flush=True)
            continue
        resolved = resolve_model_path(spec, None, args.model_root)
        local_existing = resolved if Path(resolved).is_dir() else None
        if local_existing is None:
            cached_dl = args.download_dir / mkey
            if (cached_dl / SENTINEL).is_file():
                local_existing = str(cached_dl)
            else:
                est_download_gb += spec.est_size_gb
        pending.append((mkey, m_stages, local_existing))

    cur_free = free_gb(args.download_dir)
    if args.delete_after_run == "always":
        delete_temp = True
    elif args.delete_after_run == "never":
        delete_temp = False
    else:
        delete_temp = cur_free < (est_download_gb + 35.0)

    print(
        f"=== Pipeline Plan: {len(pending)} models | free_disk={cur_free:.1f} GiB | "
        f"est_download={est_download_gb:.1f} GiB | delete_after_run={delete_temp} ===",
        flush=True,
    )
    if not pending:
        refresh_summaries(args.out_dir)
        return

    ready_q: queue.Queue[tuple[str, list[str], str, bool] | None] = queue.Queue()
    state_lock = threading.Lock()
    inflight_temp_models = 0
    disk_freed_evt = threading.Event()
    pipeline_results: list[dict] = []

    def producer() -> None:
        nonlocal inflight_temp_models
        try:
            for mkey, m_stages, local_existing in pending:
                spec = MODEL_REGISTRY[mkey]
                if local_existing is not None:
                    print(f"[DL] Reusing local model {mkey}: {local_existing}", flush=True)
                    is_temp = Path(local_existing).parent == args.download_dir
                    if is_temp:
                        with state_lock:
                            inflight_temp_models += 1
                    ready_q.put((mkey, m_stages, local_existing, is_temp))
                    continue

                # Disk-aware gating: wait for GPU consumer to finish & delete earlier models
                needed_gb = spec.est_size_gb + args.min_free_gb
                while True:
                    avail = free_gb(args.download_dir)
                    with state_lock:
                        can_wait = delete_temp and inflight_temp_models > 0
                    if avail >= needed_gb or not can_wait:
                        break
                    print(
                        f"[DL] Waiting for disk space before {mkey}: "
                        f"free={avail:.1f} GiB < need={needed_gb:.1f} GiB "
                        f"(inflight={inflight_temp_models})...",
                        flush=True,
                    )
                    disk_freed_evt.clear()
                    disk_freed_evt.wait(timeout=15.0)

                avail = free_gb(args.download_dir)
                if avail < spec.est_size_gb + 2.0:
                    print(
                        f"[DL] WARN low disk ({avail:.1f} GiB) for {mkey} (~{spec.est_size_gb:.0f} GiB); "
                        "attempting download anyway.",
                        flush=True,
                    )

                dest = args.download_dir / mkey
                try:
                    download_model(spec, dest, args.source)
                except Exception as exc:
                    print(f"[DL] ERROR skipping {mkey}: {exc}", flush=True)
                    pipeline_results.append(
                        {"model_key": mkey, "status": "download_failed", "error": str(exc)}
                    )
                    continue

                with state_lock:
                    inflight_temp_models += 1
                ready_q.put((mkey, m_stages, str(dest), True))
        finally:
            ready_q.put(None)

    dl_thread = threading.Thread(target=producer, daemon=True)
    dl_thread.start()

    while True:
        item = ready_q.get()
        if item is None:
            break
        mkey, m_stages, mpath, is_temp = item
        t0 = time.time()
        print(
            f"\n[GPU] >>> START {mkey} | stages={m_stages} | path={mpath}",
            flush=True,
        )
        cmd = [
            sys.executable,
            str(HERE / "run_suite.py"),
            "--models",
            mkey,
            "--model-path",
            mpath,
            "--stages",
            ",".join(m_stages),
            "--attention-backend",
            args.attention_backend,
            "--out-dir",
            str(args.out_dir),
        ]
        if args.skip_existing:
            cmd.append("--skip-existing")
        proc = subprocess.run(cmd)
        dt = round(time.time() - t0, 1)
        print(
            f"[GPU] <<< END   {mkey} rc={proc.returncode} ({dt}s)",
            flush=True,
        )
        pipeline_results.append(
            {
                "model_key": mkey,
                "stages": m_stages,
                "returncode": proc.returncode,
                "elapsed_s": dt,
            }
        )
        refresh_summaries(args.out_dir)

        if is_temp:
            if delete_temp:
                print(
                    f"[CLEAN] Deleting finished temp weights {mpath} "
                    f"(free before={free_gb(args.download_dir):.1f} GiB)...",
                    flush=True,
                )
                shutil.rmtree(mpath, ignore_errors=True)
                print(
                    f"[CLEAN] Free disk after delete: {free_gb(args.download_dir):.1f} GiB",
                    flush=True,
                )
            with state_lock:
                inflight_temp_models = max(0, inflight_temp_models - 1)
            disk_freed_evt.set()

    dl_thread.join()
    (args.out_dir / "pipeline_log.json").write_text(
        json.dumps(pipeline_results, indent=2) + "\n"
    )
    refresh_summaries(args.out_dir)
    print(f"=== Pipeline Complete! Summary: {args.out_dir / 'summary.md'} ===", flush=True)


if __name__ == "__main__":
    main()

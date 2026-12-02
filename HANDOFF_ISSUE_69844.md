# Issue #69844 跨 GPU 评测交接文档（RTX 4090 / A6000 → Colab A100 / H100 / PRO 6000）

> **关联 Issue**：[vllm-project/vllm#69844](https://github.com/vllm-project/vllm/issues/69844) — `[RFC][Multimodal]: Preemptible vision encoding via zero-cross-frame micro-chunking and layer-boundary yields on colocated GPUs`  
> **当前分支**：`exp/issue-69844-preemptible-vit`（**未改动任何 vLLM 核心代码**）  
> **测试套件目录**：`benchmarks/mm_vit_hol/`

---

## 1. 已完成基线：RTX 4090 48GB (`sm_89`) × RTX A6000 48GB (`sm_86`)（10 个原版模型）

两张 48GB 卡均已完成全量 10 个原版模型的独占卡评测，结果与横向对比表位于：
- `benchmarks/mm_vit_hol/results/rtx4090_48g/summary.md`
- `benchmarks/mm_vit_hol/results/a6000_48g/summary.md`
- `benchmarks/mm_vit_hol/results/cross_gpu_summary.md`

### 核心跨卡摘要（`Decode p50` / `纯 ViT (倍数)` / `Atomic p99 → 最佳 Yield p99`）

| 模型 | 4K 单图：A6000 (`sm_86`) | 4K 单图：RTX 4090 (`sm_89`) | 32f 784p 视频：A6000 (`sm_86`) | 32f 784p 视频：RTX 4090 (`sm_89`) |
|---|---:|---:|---:|---:|
| **Qwen2.5-VL-7B** | 22.7ms / 394ms (17.3×) / **417→61ms** | 16.8ms / 270ms (16.1×) / **284→45ms** | 22.7ms / 1078ms (47.4×) / **1087→95ms** | 16.8ms / 755ms (45.0×) / **759→63ms** |
| **Qwen2.5-VL-3B** | 11.5ms / 391ms (34.0×) / **401→49ms** | 9.8ms / 270ms (27.6×) / **277→37ms** | 11.5ms / 1062ms (92.5×) / **1066→83ms** | 9.8ms / 755ms (77.2×) / **748→57ms** |
| **Qwen3-VL-8B** | 24.1ms / **557ms (23.1×)** / **586→68ms** | 18.6ms / **399ms (21.4×)** / **413→51ms** | 24.1ms / 95ms* (4.0×) / **119→43ms** | 18.6ms / 63ms* (3.4×) / **81→43ms** |
| **InternVL3.5-8B** | 24.1ms / 80ms (3.3×) / **103→37ms** | 18.7ms / 55ms (2.9×) / **72→35ms** | 24.1ms / 279ms (11.5×) / **296→37ms** | 18.7ms / 200ms (10.7×) / **212→37ms** |
| **InternVL3.5-14B** | 42.2ms / 79ms (1.9×) / **122→55ms** | 31.5ms / 55ms (1.7×) / **85→48ms** | 42.2ms / 281ms (6.7×) / **319→55ms** | 31.5ms / 202ms (6.4×) / **227→50ms** |
| **Gemma-3-12B** | 38.5ms / 185ms (4.8×) / **228→108ms** | 29.8ms / 126ms (4.2×) / **156→79ms** | — | — |
| **Kimi-VL-A3B** | 17.1ms / 77ms (4.5×) / **100→31ms** | 13.9ms / 59ms (4.2×) / **76→23ms** | — | — |

已证实的 4 条关键规律：
1. **L2 Cache 负开销律**：4090（72 MiB L2）上 `Qwen2.5-VL` 32f 784p Part A `c2/c1` 提速 **-12%～-14%**；A6000（6 MiB L2）为 `+1.9%～+6.6%` 开销。A100（40 MiB L2）/ H100（50 MiB L2）可进一步验证大 L2 行为。
2. **SM 数量决定 Part A 最小粒度**：`InternVL3.5` `c1`（1,024 patches）在 84 SM 的 A6000 上膨胀 `+31%～+36%`，在 128 SM 的 4090 上扩大到 `+115%～+126%`；最优粒度应按 **~3,000–4,500 patches/微片**自适应。
3. **DeepStack 暂存修正**：`Qwen3-VL-8B` Part B 需暂存 **`131.5 MiB`**（含 `95.6 MiB` DeepStack），是 RFC 估算 `40 MiB` 的 **3.3×**。
4. **双流 & EncoderCG 均无效**：`dual_stream_same_proc` 两张卡全面落败且膨胀 ViT +6%～+134%；`EncoderCudaGraph` 对重视觉全部 0 hit / 6 miss。

---

## 2. 数据中心单卡 80GB+ 评测计划（Colab A100 / H100 → PRO 6000）

### 模型组合（`dc80g` 预设，按体积从小到大排列以实现「边下边测」零空等）

| 顺序 | Key | 模型 | 权重 (GiB) | 评测目标 |
|---:|---|---|---:|---|
| 1 | `qwen2_5_vl_3b` | `Qwen/Qwen2.5-VL-3B-Instruct` | 7.0 | 最快下完先启动 GPU；小 LLM 极端 ViT/Decode 比 |
| 2 | `qwen2_5_vl_7b` | `Qwen/Qwen2.5-VL-7B-Instruct` | 15.4 | 全卡核心锚点（3090 / A6000 / 4090 / A100 / H100） |
| 3 | `internvl3_5_8b` | `OpenGVLab/InternVL3_5-8B-HF` | 15.9 | Multi-Tile (`InternViT-300M`) SM 饱和锚点 |
| 4 | `qwen3_vl_8b` | `Qwen/Qwen3-VL-8B-Instruct` | 16.3 | 全层 full-attn + DeepStack 锚点（含新增 `vid_32f_784_fullres` `[16,50,50]` 不缩放高分视频测试） |
| 5 | `gemma3_27b` | `google/gemma-3-27b-it` | 51.1 | 27B Dense 非 Qwen + Pan-and-Scan 896×896 crops |
| 6 | `qwen3_vl_30b_a3b` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 57.9 | **核心大 MoE 对照**：3B 激活极快 decode + 完整 27L Qwen3 ViT |
| 7 | `qwen3_vl_32b` | `Qwen/Qwen3-VL-32B-Instruct` | 62.1 | 同 27L ViT 下的 32B Dense 对照 |
| 8 | `internvl3_5_38b` | `OpenGVLab/InternVL3_5-38B-HF` | 71.5 | **巨型 InternViT-6B (45L, dim=3200)**；若在 A100 80GB 上 OOM，H100 可改跑 `dc80g_no38b` 留待 PRO 6000 96GB 测（另已预置 `internvl3_5_30b_a3b` 57.5 GiB 备选） |

### 流水线执行机制（`run_pipeline.py` + `colab_run.sh`）
- **生产者-消费者并行**：后台线程按从小到大顺序通过 HuggingFace（自动开启 `hf_transfer`，失败自动回退 ModelScope）拉取模型；第 1 个 7 GiB 模型下完后 GPU 立即开测，后续 51–72 GiB 大模型全部在 GPU 跑前序模型期间后台下载完成。
- **磁盘空间自动保护**：`--delete-after-run auto` 在检测到磁盘剩余空间小于待下载总量 + 35 GiB 时自动开启「测完即删」+「下载前空间门控」，将峰值本地盘占用控制在 ~135 GiB 以内（适配 Colab ~180–200 GiB 本地盘）。
- **每模型实时落盘汇总**：每跑完 1 个模型立即刷新 `summary.md` 与 `cross_gpu_summary.md`，防断连丢数。

### 在 Colab A100 / H100 上的一键启动命令
```bash
# 1. 拉取分支（利用已配置的 GitHub SSH 与 HF token）
git clone -b exp/issue-69844-preemptible-vit git@github.com:shuoyue21/vllm.git
cd vllm

# 2. A100 80GB 全套（边下载边跑，自动磁盘回收）
bash benchmarks/mm_vit_hol/colab_run.sh a100_80g dc80g hf

# 3. H100 80GB（如果 InternVL3.5-38B 在 A100 80GB 上 OOM，则改用 dc80g_no38b，38B 留给 PRO 6000 96GB）
bash benchmarks/mm_vit_hol/colab_run.sh h100_80g dc80g_no38b hf

# 4. 跑完后提交结果回分支（忽略子模式临时 JSON，只提顶层汇总 JSON 与 summary）
git add -f benchmarks/mm_vit_hol/results/<gpu_tag>/env_metadata.json \
  benchmarks/mm_vit_hol/results/<gpu_tag>/*/partA.json \
  benchmarks/mm_vit_hol/results/<gpu_tag>/*/partA_cg_isolated.json \
  benchmarks/mm_vit_hol/results/<gpu_tag>/*/partB_img.json \
  benchmarks/mm_vit_hol/results/<gpu_tag>/*/partB_vid.json \
  benchmarks/mm_vit_hol/results/<gpu_tag>/summary.md \
  benchmarks/mm_vit_hol/results/cross_gpu_summary.md
```

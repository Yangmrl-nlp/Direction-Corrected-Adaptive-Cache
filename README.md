<div align="center">
  <a href="https://yangmrl-nlp.github.io/Direction-Corrected-Adaptive-Cache/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/dca2-dark.svg">
      <img src="docs/assets/dca2.svg" width="264" alt="DCA²">
    </picture>
  </a>
  <h2>Direction-Corrected Adaptive Cache Reuse for Efficient Multimodal Diffusion Inference</h2>
  <p>
    <a href="https://arxiv.org/pdf/2612.46222"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv coming soon"></a>
    <a href="https://yangmrl-nlp.github.io/Direction-Corrected-Adaptive-Cache/"><img src="https://img.shields.io/badge/Project-Page-e4572e.svg?logo=github&amp;logoColor=white" alt="Project page"></a>
    <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab.svg?logo=python&amp;logoColor=white" alt="Python 3.10+"></a>
    <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg?logo=pytorch&amp;logoColor=white" alt="PyTorch with CUDA"></a>
  </p>
  <p><a href="#method">Method</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="REPRODUCE.md">Reproduction guide</a></p>
</div>

**DCA² accelerates diffusion inference without retraining.** It checks whether cached features still follow the current denoising trajectory, reuses expensive attention and MLP outputs when possible, and corrects the cache after a refresh.

On **5,000 COCO validation prompts**, FLUX.1-dev takes **4.73 s** per image with the fast preset, down from **11.70 s** with dense inference. The quality preset takes **5.81 s** and reaches **24.82 dB PSNR** against paired dense outputs.

[![FLUX.1-dev outputs for a cat and a tennis player across dense inference, four baselines and two DCA² thresholds](docs/assets/comparison.jpg)](https://yangmrl-nlp.github.io/Direction-Corrected-Adaptive-Cache/#compare)

<p align="center"><em>Two FLUX.1-dev prompts. Times in the figure are per example.</em><br>
<a href="https://yangmrl-nlp.github.io/Direction-Corrected-Adaptive-Cache/#compare"><strong>Drag the divider to compare images, video frames and edits →</strong></a></p>

## Method

Two residuals can have similar magnitudes but point in different directions. A cached feature can therefore introduce drift even when its magnitude looks stable.

[![DCA² method showing refresh and reuse timesteps, sampled token probing and full-cache error calibration](docs/assets/method.png)](docs/assets/method.png)

1. **Decide when to refresh.** The [refresh gate](DCA_Cache/general/core.py) compares the current first-block residual with a reconstruction on 64 sampled visual tokens. A high relative error triggers full computation.
2. **Reuse features with current conditioning.** The [controller](DCA_Cache/general/stack.py) replays costly attention and MLP features in interior blocks while updating lightweight modulation for the current step.
3. **Correct the next cache.** On eligible refreshes, [ridge regression](DCA_Cache/general/full_cache_affine.py) estimates the discrepancy between the previous and newly computed features. The correction updates the cache for future reuse and leaves the current output unchanged.

## Results

The paper reports the following latencies on NVIDIA RTX 6000D GPUs with **20 requested sampling steps**. Speedups are relative to each model’s dense run. A larger threshold allows more reuse.

| Model | Benchmark | Dense | Quality · θ = 0.1 | Speed · θ = 0.2 |
|:--|:--|--:|--:|--:|
| FLUX.1-dev | COCO 2017 val | 11.70 s | 5.81 s · 2.01× | 4.73 s · **2.47×** |
| Qwen-Image-Edit | GEditBench | 63.48 s | 36.22 s · 1.75× | 28.12 s · **2.26×** |
| HunyuanVideo | VBench 2.0 | 222.63 s | 121.25 s · 1.84× | 99.30 s · **2.24×** |
| Wan2.1-T2V-1.3B | VBench 2.0 | 100.70 s | 54.17 s · 1.86× | 45.58 s · **2.21×** |
| MiniMax-H3 | VBench 2.0 | 133.04 s | 95.50 s · 1.39× | 68.67 s · **1.94×** |

[Compare task scores at both thresholds](https://yangmrl-nlp.github.io/Direction-Corrected-Adaptive-Cache/#results) · [Reproduce the benchmarks](REPRODUCE.md)

<details>
<summary><strong>Paired fidelity and editing scores</strong></summary>

PSNR, SSIM and LPIPS compare generated images or videos with dense outputs for the same prompts and seeds. Each pair of numbers lists θ = 0.1 first and θ = 0.2 second.

| Model | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|
| FLUX.1-dev | 24.82 / 22.02 | 0.8597 / 0.7581 | 0.1597 / 0.3513 |
| HunyuanVideo | 27.41 / 24.42 | 0.8832 / 0.8204 | 0.1340 / 0.2503 |
| Wan2.1-T2V-1.3B | 24.38 / 22.51 | 0.8208 / 0.7617 | 0.1622 / 0.2608 |
| MiniMax-H3 | 24.78 / 21.85 | 0.8167 / 0.7288 | 0.1287 / 0.1834 |

For Qwen-Image-Edit, VIEScore overall scores are **7.464 / 7.380** on GEdit-CN and **7.500 / 7.401** on GEdit-EN. Dense scores are 7.490 and 7.458, respectively.

</details>

## Quick start

### Check a single case without a GPU

Use Python 3.10+ from the repository root. The dry run validates the manifest and options, prints the resolved configuration and exits before loading weights or creating outputs.

```bash
git clone https://github.com/Yangmrl-nlp/Direction-Corrected-Adaptive-Cache.git
cd Direction-Corrected-Adaptive-Cache
PYTHON=python3 ./scripts/run_coco2017.sh generate \
  --model-path models/FLUX.1-dev --gpus 0 \
  --cases coco_val2017_000000000139 \
  --output outputs/flux --dry-run
```

### Generate a dense and cached pair

For inference, use Linux with CUDA, Python 3.12 and a local FLUX.1-dev checkpoint. Set `--model-path` to the checkpoint directory.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
export PYTHON=.venv/bin/python
"$PYTHON" run.py doctor

./scripts/run_coco2017.sh generate \
  --model-path models/FLUX.1-dev --gpus 0 \
  --cases coco_val2017_000000000139 --preset flux_quality \
  --output outputs/flux-quality
```

Compare `image.png` in the `dense/` and `stack_dynamic/` subdirectories of `outputs/flux-quality/cases/coco_val2017_000000000139/`. Use `--modes stack_dynamic` to generate only the cached output. Omit `--cases` for all 5,000 prompts.

### Choose a model

| Model | GPUs | Presets | Run instructions |
|:--|:--:|:--|:--|
| FLUX.1-dev | 1 | `flux_quality`, `flux_fast` | [COCO](REPRODUCE.md#generation) · [DrawBench](benchmarks/BENCHMARKS.md) |
| Wan2.1-T2V-1.3B | 1 | `wan_quality`, `wan_fast` | [Wan2.1 checkout](REPRODUCE.md#environment-setup) |
| MiniMax-H3 | 2 | `h3_quality`, `h3_fast` | [Video generation](REPRODUCE.md#generation) |
| HunyuanVideo | 2 | `hunyuan_quality`, `hunyuan_fast` | [Separate environment](REPRODUCE.md#environment-setup) |
| Qwen-Image-Edit | 1 | `dca2_slow`, `dca2_fast` | [GEditBench](benchmarks/BENCHMARKS.md#geditbench-qwen-image-edit) |

The four main runners read [preset values](configs/main_presets.json) with calibration strength η = 0.75 and ridge coefficient κ = 0.3. The HunyuanVideo wrapper retains its original θ = 0.3 default. **Pass an explicit paper preset** to reproduce either row setting.

## Development

```bash
python -m unittest discover -s tests -v
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
```

The manifest and CLI tests use only the Python standard library. Install PyTorch to include CPU gate and calibration tests. The [project page](docs/index.html) is a static site served from `docs/`.

Model weights, judge checkpoints and full datasets are external. See the [source and attribution notes](THIRD_PARTY_NOTICES.md) for dependencies and upstream terms.

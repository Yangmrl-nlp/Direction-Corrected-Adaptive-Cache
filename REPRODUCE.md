# Reproducing DCA² experiments

[Project overview](README.md) · [DrawBench and GEditBench](benchmarks/BENCHMARKS.md)

Run the commands from the repository root on Linux with CUDA. Obtain model weights separately and adjust the paths below. The main generation scripts run all cases in the selected manifest unless you supply `--cases`.

## Environment setup

```bash
# FLUX, Wan, and MiniMax-H3
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run.py doctor

# HunyuanVideo uses a separate environment with Transformers 4.x.
python3.12 -m venv .venv-hunyuan
.venv-hunyuan/bin/pip install -r requirements-hunyuan.txt

# Clone only the native repositories you need.
mkdir -p third_party
git clone https://github.com/Wan-Video/Wan2.1.git third_party/Wan2.1
git clone https://github.com/Tencent/HunyuanVideo.git third_party/HunyuanVideo
```

## Generation

Select physical devices with `--gpus`. H3 and HunyuanVideo require two GPUs. These commands select the paper’s fast preset (θ = 0.2). Change the suffix from `_fast` to `_quality` for θ = 0.1 and use a fresh output directory.

```bash
export PYTHON=.venv/bin/python

# COCO 2017: FLUX.1-dev
./scripts/run_coco2017.sh generate --model-path models/FLUX.1-dev \
  --gpus 0 --preset flux_fast --output outputs/flux

# VBench 2.0: choose a video model
./scripts/run_vbench2.sh generate wan --model-path models/Wan2.1-T2V-1.3B \
  --native-repo third_party/Wan2.1 --gpus 0 --preset wan_fast --output outputs/wan

./scripts/run_vbench2.sh generate h3 --model-path models/MiniMax-H3 \
  --gpus 0,1 --preset h3_fast --output outputs/h3

PYTHON=.venv-hunyuan/bin/python ./scripts/run_vbench2.sh generate hunyuan \
  --model-path models/hunyuan_ckpts --native-repo third_party/HunyuanVideo \
  --gpus 0,1 --preset hunyuan_fast --output outputs/hunyuan
```

### Settings and outputs

The wrappers request 20 sampling steps and run paired `dense,stack_dynamic` modes by default. Use `--modes stack_dynamic` for DCA² alone. A dry run with `--dry-run` checks argument values and manifest contents. It does not check GPU availability or the checkpoint paths.

- [Named presets](configs/main_presets.json) set the threshold, calibration strength (0.75), ridge coefficient (0.3) and refresh guards. Explicit flags such as `--threshold` take precedence.
- H3 uses full evaluations at steps 0–4 for `h3_fast` and 0–3 plus 18 for `h3_quality`. Calibration starts at step 4. Changing only the threshold retains the current refresh schedule.
- The HunyuanVideo wrapper defaults to `hunyuan_default` (θ = 0.3) when no preset is provided. Use the commands above for the paper settings.
- Each `cases/<case_id>/<mode>/` directory contains generated media, `config.json`, `steps.json`, `calibration_events.json` and a final `complete.json`. Use a new output root after changing the code or settings. A matching completed run can resume in place.
- Use the same manifest and seed for generation and evaluation. The default seed is 42 plus any manifest `seed_index`. An explicit per-case `seed` takes priority. When generating a subset, supply a matching subset manifest to the evaluator.

To prepare disjoint generation manifests, run the following command. Pass one file per process with `--manifest` and give each process its own output root.

```bash
"$PYTHON" run.py shard --manifest manifests/coco2017.json --shards 2 --output outputs/shards
"$PYTHON" run.py generate --help
```

## Evaluation

### Paired fidelity and speedup

```bash
./scripts/run_vbench2.sh fidelity --root outputs/h3 --reference outputs/h3 --gpu 0
./scripts/run_coco2017.sh fidelity --root outputs/flux --reference outputs/flux --gpu 0
```

For Wan or HunyuanVideo, replace the output paths. The reference must contain matching `cases/<case_id>/dense` outputs. PSNR, SSIM, LPIPS, generation latency, and speedup are saved to `analysis/fidelity.json`. Scores are case means. Video PSNR uses overall RGB MSE. Generation time includes encoding, denoising, and decoding, excluding loading and export.

### VBench 2.0

Prepare a separate `.venv-vbench` environment with the official VBench 2.0 dependencies and judge checkpoints.

```bash
git clone https://github.com/Vchitect/VBench.git third_party/VBench
git -C third_party/VBench checkout fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490

./scripts/run_vbench2.sh evaluate --root outputs/h3 \
  --vbench-repo third_party/VBench --runtime-root models/vbench_runtime \
  --eval-python .venv-vbench/bin/python --gpu 0
```

The offline runtime requires populated `models/`, `hfhub/`, and `torch/` caches, including `models/Qwen/Qwen2.5-VL-3B-Instruct` and `models/cotracker/cotracker2.pth`. Source hashes are checked against `configs/vbench_sources.json`. Results are written to `evaluation/stack_dynamic/RESULTS.json`.

The full manifest contains 3,209 videos across 18 dimensions. Subsets must retain complete prompt groups (3 samples, or 20 for Diversity) and are not full-suite evaluations. Dense outputs are unnecessary for VBench scoring.

### COCO 2017 text-image scores

Provide local CLIP ViT-L/14 weights. Install the official `image-reward` package in a separate environment and make its ImageReward-v1.0 weights available.

```bash
./scripts/run_coco2017.sh clip --root outputs/flux \
  --clip-model models/clip-vit-large-patch14 --gpu 0

PYTHON=.venv-imagereward/bin/python ./scripts/run_coco2017.sh imagereward \
  --root outputs/flux --gpu 0
```

Results are saved to `analysis/clip.json` and `analysis/imagereward.json`. CLIP reports normalized image-text cosine similarity ×100. These scores use COCO 2017 validation prompts. Paired fidelity uses dense-generated images as the reference.

## Additional benchmarks

See [benchmarks/BENCHMARKS.md](benchmarks/BENCHMARKS.md) for DrawBench and GEditBench, with wrappers in `scripts/run_drawbench.sh` and `scripts/run_geditbench.sh`. Model weights, full datasets, judge weights, and generated results are external. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution.

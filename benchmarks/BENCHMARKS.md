# DrawBench and GEditBench

This folder contains experiment runners for FLUX.1-dev DrawBench and Qwen-Image-Edit GEditBench. Run commands from the repository root. Scripts do not download checkpoints or datasets. Keep generated images, predictions, judge responses, weights, and dataset files outside this repository. Convenience wrappers are in scripts/run_drawbench.sh and scripts/run_geditbench.sh.

The default base seed is 42. GEditBench uses the base seed plus the manifest index; paired methods use matching seeds.

## DrawBench (FLUX.1-dev, 200 prompts)

Install the repository inference dependencies listed in requirements.txt. For GEditBench, install the helper dependencies with python -m pip install -r requirements-benchmarks.txt in the corresponding environment.

Inputs: a 200-row DrawBench CSV with Prompts and Category columns; local FLUX.1-dev weights; a local CLIP ViT-L/14 checkpoint; and, for ImageReward, its checkpoint/config and bert-base-uncased tokenizer.

Prepare a dense reference run:

~~~bash
export PYTHONPATH="$PWD/benchmarks/drawbench/source/ours"
export FLUX_MODEL=/models/FLUX.1-dev
export DRAWBENCH_CSV=/datasets/drawbench/prompts.csv
export DENSE_RUN=/results/drawbench/dense
export CUDA_VISIBLE_DEVICES=0

python benchmarks/drawbench/evaluate_comparison.py prepare \
  --output "$DENSE_RUN" --csv "$DRAWBENCH_CSV" --model "$FLUX_MODEL" \
  --steps 20 --width 1024 --height 1024 --guidance 3.5
python benchmarks/drawbench/evaluate_comparison.py generate \
  --output "$DENSE_RUN" --model "$FLUX_MODEL" --shard 0 --shards 2
~~~

Run the same generate command in another process on a second available GPU with shard 1. Generation resumes completed samples. Timing includes prompt encoding, denoising, and VAE decode, and excludes loading, warmup, image export, and metrics.

Run validation first, then full paired comparisons:

~~~bash
export RUN=/results/drawbench/paired
python benchmarks/drawbench/run_comparison.py prepare --output "$RUN" --reference "$DENSE_RUN"

python benchmarks/drawbench/run_comparison.py generate \
  --output "$RUN" --reference "$DENSE_RUN" --gpu 0 \
  --methods ours_slow,ours_fast \
  --phase validate

python benchmarks/drawbench/run_comparison.py generate \
  --output "$RUN" --reference "$DENSE_RUN" --gpu 0 \
  --methods ours_slow,ours_fast \
  --phase generate
~~~

DCA² presets in the runner: theta=0.1/0.2, eta=0.75, kappa=0.3. Validation checks disabled-cache output against Dense. The paired run produces per-case traces and method timing.

For text-image metrics, install the official image-reward package and provide local metric model paths:

~~~bash
export CLIP_MODEL=/models/clip-vit-large-patch14
export IMAGEREWARD_WEIGHTS=/models/ImageReward.pt
export IMAGEREWARD_MED_CONFIG=/models/med_config.json
export IMAGEREWARD_BERT=/models/bert-base-uncased

for method in dense ours_slow ours_fast; do
  python benchmarks/drawbench/evaluate_comparison.py evaluate \
    --output "$RUN/$method" --clip "$CLIP_MODEL" \
    --reward "$IMAGEREWARD_WEIGHTS" --med-config "$IMAGEREWARD_MED_CONFIG" \
    --bert "$IMAGEREWARD_BERT"
  python benchmarks/drawbench/run_comparison.py fidelity \
    --output "$RUN/$method" --reference "$DENSE_RUN"
done
python benchmarks/drawbench/run_comparison.py table --output "$RUN" --reference "$DENSE_RUN"
~~~

Run the metric evaluator once per method directory. Results are written under metrics/ and results/. CLIP raw cosine x100 is distinguished from conventional CLIPScore. PSNR and SSIM compare generated images with paired dense outputs, not ground truth.

## GEditBench (Qwen-Image-Edit)

Inputs: a local GEditBench dataset in datasets.load_from_disk format; local Qwen-Image-Edit weights; an official Step1X-Edit/GEdit-Bench checkout for the VIEScore prompts; and a running OpenAI-compatible SGLang judge endpoint with the Qwen2.5-VL judge available.

Prepare input images and manifest:

~~~bash
export GED_DATASET=/datasets/Geditbench
export GED_RUN=/results/geditbench
export QWEN_EDIT_MODEL=/models/Qwen-Image-Edit

python benchmarks/geditbench/prepare_manifest.py \
  --dataset "$GED_DATASET" --output "$GED_RUN"
~~~

Generate the Dense reference before cached methods. Once Dense completes, validate DCA² on two fixed samples with scripts/run_geditbench.sh validate-slow or validate-fast before generating the full outputs:

~~~bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/geditbench/run_gedit_qwen.py \
  --model "$QWEN_EDIT_MODEL" --manifest "$GED_RUN/manifest.json" \
  --output "$GED_RUN" --method dense --steps 20 --phase generate

CUDA_VISIBLE_DEVICES=0 python benchmarks/geditbench/run_gedit_qwen.py \
  --model "$QWEN_EDIT_MODEL" --manifest "$GED_RUN/manifest.json" \
  --output "$GED_RUN" --method dca2_slow --steps 20 --phase generate
CUDA_VISIBLE_DEVICES=0 python benchmarks/geditbench/run_gedit_qwen.py \
  --model "$QWEN_EDIT_MODEL" --manifest "$GED_RUN/manifest.json" \
  --output "$GED_RUN" --method dca2_fast --steps 20 --phase generate

~~~

Start the SGLang judge server separately, then score and summarize:

~~~bash
export VIESCORE_REPO=/src/Step1X-Edit/GEdit-Bench
export GED_SCORES=/results/geditbench-viescore

python benchmarks/geditbench/geditbench_eval_sglang.py \
  --dataset "$GED_DATASET" --images-root "$GED_RUN" --out "$GED_SCORES" \
  --viescore-root "$VIESCORE_REPO" --endpoint http://127.0.0.1:32080 \
  --judge-model Qwen2.5-VL-72B-Instruct-AWQ \
  --methods dense dca2_slow dca2_fast --workers 4

python benchmarks/geditbench/geditbench_summarize.py --results-root "$GED_SCORES"
~~~

Use --limit N for a smoke test. Evaluations resume from completed records; --retry-errors retries previously failed samples. The evaluator imports official prompt definitions from the provided checkout. OS is computed per sample as sqrt(SC * PQ). The summary reports per-category results and an unweighted category-macro average separately for Chinese and English.

## Included and external files

Included are DCA² experiment runners, result parsers, and dense reference generation for fidelity and speedup evaluation. Datasets, FLUX/Qwen weights, metric and judge weights, generated results, and logs are external. Obtain them separately under their applicable terms. See THIRD_PARTY_NOTICES.md for external sources and attribution.

# Sources and attribution

The repository includes DCA² and benchmark evaluation scripts. Model weights, full benchmark datasets, official model repositories, and judge weights are not bundled.

- FLUX.1-dev: Black Forest Labs; native Diffusers integration. Checkpoint use remains subject to its model license.
- MiniMax-H3: MiniMax; native Diffusers ModularPipeline. Checkpoint use remains subject to its model license.
- Wan2.1: https://github.com/Wan-Video/Wan2.1 — external native model implementation.
- HunyuanVideo: https://github.com/Tencent/HunyuanVideo — external native model implementation. Two-device loading follows the main experiment's placement, tokenization and sampling calls.
- VBench 2.0: https://github.com/Vchitect/VBench — official prompts/metadata and judges; version fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490. Bundled manifests are the prompt selection records used by our experiment; upstream dataset and code terms continue to apply.
- COCO 2017 captions: https://cocodataset.org/ — only selected captions/IDs are included, not images. Respect the upstream annotation and image licenses.
- CLIP: OpenAI ViT-L/14; LPIPS: Richard Zhang et al., Alex v0.1; ImageReward: ImageReward-v1.0. Install their implementations and weights separately.

No new license is asserted for upstream content.

## Benchmark implementations and evaluation

The scripts under benchmarks/ are research code for the DrawBench and GEditBench experiments, including DCA² and dense reference generation. GEditBench evaluation imports official prompt definitions from a separately obtained Step1X-Edit/GEdit-Bench checkout. Dataset, model, judge checkpoint, and metric-weight licenses remain with their upstream providers. No upstream license is replaced or implied by this project.

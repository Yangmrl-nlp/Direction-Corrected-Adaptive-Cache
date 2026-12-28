"""Run a pinned official dimension with documented runtime-only adaptations."""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--videos", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dimension", required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--runtime-root", type=Path, required=True)
    p.add_argument("--vbench-repo", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    assert a.gpu >= 0
    r = a.runtime_root.resolve()
    v = a.vbench_repo.resolve()
    a.videos = a.videos.resolve()
    a.metadata = a.metadata.resolve()
    a.output = a.output.resolve()
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(a.gpu),
        VBENCH2_CACHE_DIR=str(r / "models"),
        TORCH_HOME=str(r / "torch"),
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_CACHE=str(r / "hfhub"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        USE_HF="1",
    )
    a.output.mkdir(parents=True, exist_ok=True)

    link = a.output / "vbench2"
    if not link.exists():
        link.symlink_to(v / "vbench2", target_is_directory=True)
    os.chdir(a.output)
    sys.path.insert(0, str(v))
    sys.path.insert(0, str(v / "vbench2/third_party"))
    import torch

    torch.set_num_threads(4)
    import random
    import numpy as np

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    import llava.model.builder as builder

    original = builder.load_pretrained_model

    def load(*args, **kwargs):
        kwargs["attn_implementation"] = "sdpa"
        return original(*args, **kwargs)

    builder.load_pretrained_model = load
    if a.dimension == "Human_Clothes":
        import vbench2.human_clothes as clothes

        clothes_original = clothes.load_pretrained_model

        def clothes_load(*args, **kwargs):
            kwargs["attn_implementation"] = "sdpa"
            return clothes_original(*args, **kwargs)

        clothes.load_pretrained_model = clothes_load
    if a.dimension == "Instance_Preservation":
        import vbench2.third_party.Instance_detector.test as instance

        original_model = instance.get_model_tokenizer

        def instance_model(name, *args, **kwargs):
            if name == "Qwen/Qwen2.5-VL-3B-Instruct":
                name = str(r / "models" / name)
            kwargs["attn_impl"] = "sdpa"
            return original_model(name, *args, **kwargs)

        instance.get_model_tokenizer = instance_model
    original_hub = torch.hub.load

    def hub(repo, model, *args, **kwargs):
        if repo == "facebookresearch/co-tracker" and model == "cotracker2":
            from cotracker.predictor import CoTrackerPredictor

            return CoTrackerPredictor(
                checkpoint=str(r / "models/cotracker/cotracker2.pth"),
                v2=True,
                window_len=8,
            )
        return original_hub(repo, model, *args, **kwargs)

    torch.hub.load = hub

    data = json.loads(a.metadata.read_text())
    expected = []
    for item in data:
        if a.dimension in item["dimension"]:
            expected.extend(
                f"{item['prompt_en'][:180]}-{i}.mp4"
                for i in range(20 if a.dimension == "Diversity" else 3)
            )
    assert expected and all((a.videos / f).is_file() for f in expected)
    from vbench2 import VBench2

    a.output.mkdir(parents=True, exist_ok=True)

    engine = VBench2(torch.device("cuda"), str(a.metadata), str(a.output))
    engine.evaluate(
        str(a.videos), name="subset", dimension_list=[a.dimension], local=True
    )
    (a.output / "runtime.json").write_text(
        json.dumps(
            dict(
                dimension=a.dimension,
                n_expected=len(expected),
                vbench_commit="fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490",
                attention="SDPA for LLaVA judge; original questions and decision rules unchanged",
                cotracker="Bundled official CoTracker2 implementation, window8, official facebook/cotracker weights",
                gpu=a.gpu,
                torch=torch.__version__,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

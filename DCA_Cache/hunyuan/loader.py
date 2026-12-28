"""Native HunyuanVideo loader extracted from the main experiment."""

import functools
import os
import sys
from pathlib import Path
import torch


class NativeHunyuan:
    def __init__(self, model_path, repo_path):
        self.profile = {}

        os.environ["MODEL_BASE"] = str(Path(model_path))
        sys.path.insert(0, str(Path(repo_path)))
        from hyvideo.config import parse_args
        from hyvideo.inference import HunyuanVideoSampler
        import hyvideo.modules.models as models
        from hyvideo.modules.attenion import attention

        models.attention = functools.partial(attention, mode="torch")
        old_argv = sys.argv
        sys.argv = [
            "native_hunyuan",
            "--model-base",
            str(Path(model_path)),
            "--dit-weight",
            str(
                Path(model_path)
                / "hunyuan-video-t2v-720p/transformers/mp_rank_00_model_states.pt"
            ),
            "--video-size",
            "480",
            "832",
            "--video-length",
            "81",
            "--infer-steps",
            "20",
            "--flow-reverse",
            "--flow-shift",
            "7",
            "--embedded-cfg-scale",
            "6",
        ]
        try:
            args = parse_args()
        finally:
            sys.argv = old_argv
        self.sampler = HunyuanVideoSampler.from_pretrained(
            Path(model_path), args=args, device="cpu"
        )
        self.pipe = self.sampler.pipeline.to("cuda")
        self.sampler.device = torch.device("cuda:0")
        self.pipe.text_encoder.device = self.sampler.device
        self.pipe.text_encoder_2.device = self.sampler.device

        for encoder in (self.pipe.text_encoder, self.pipe.text_encoder_2):
            encoder.to("cuda:1")
            encoder.device = torch.device("cuda:1")
            original_encode = encoder.encode

            def encode_on_second(*args, _original=original_encode, **kwargs):
                output_device = kwargs.get("device", torch.device("cuda:0"))
                kwargs["device"] = torch.device("cuda:1")
                output = _original(*args, **kwargs)
                for field in ("hidden_state", "attention_mask", "hidden_states_list"):
                    value = getattr(output, field, None)
                    if torch.is_tensor(value):
                        setattr(output, field, value.to(output_device))
                    elif isinstance(value, (list, tuple)):
                        setattr(
                            output,
                            field,
                            type(value)(v.to(output_device) for v in value),
                        )
                return output

            encoder.encode = encode_on_second

        class PairedHunyuanPipeline(type(self.pipe)):
            @property
            def _execution_device(self):
                return next(self.transformer.parameters()).device

        self.pipe.__class__ = PairedHunyuanPipeline
        self.model = self.pipe.transformer
        self.blocks = list(self.model.double_blocks) + list(self.model.single_blocks)
        self.profile.update(
            scheduler=dict(self.pipe.scheduler.config),
            attention="native torch",
            negative_prompt=getattr(args, "neg_prompt", None),
            placement="text_encoders=cuda:1; transformer/vae=cuda:0",
        )

    def generate(self, case, steps=20):
        return self.sampler.predict(
            prompt=case["prompt"],
            height=480,
            width=832,
            video_length=81,
            seed=case["seed"],
            infer_steps=steps,
            guidance_scale=1.0,
            num_videos_per_prompt=1,
            flow_shift=7.0,
            batch_size=1,
            embedded_guidance_scale=6.0,
        )

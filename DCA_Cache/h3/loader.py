"""Native two-GPU H3 placement; no serving engine or quantization."""

import torch


def load(model_path, workflow="t2va"):
    from diffusers import ModularPipeline, ComponentsManager
    from diffusers.utils import export_to_video  # noqa: F401
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    manager = ComponentsManager()
    pipe = ModularPipeline.from_pretrained(
        model_path, workflow=workflow, components_manager=manager
    )
    transformer_name = "transformer_ref" if workflow == "ref2va" else "transformer"
    pipe.load_components(
        names=[
            "text_encoder",
            "tokenizer",
            "processor",
            "vae",
            "audio_vae",
            transformer_name,
            "scheduler",
            "audio_scheduler",
        ],
        dtype=torch.bfloat16,
        pretrained_model_name_or_path=model_path,
    )
    manager.enable_auto_cpu_offload(device="cuda:0", memory_reserve_margin="10GB")

    class ResidentPipeline(type(pipe)):
        @property
        def _execution_device(self):
            return torch.device("cuda:0")

    pipe.__class__ = ResidentPipeline
    pipe.text_encoder._hf_hook.execution_device = torch.device("cuda:1")
    add_hook_to_module(
        pipe.text_encoder.model,
        AlignDevicesHook(execution_device=torch.device("cuda:1"), io_same_device=False),
    )
    for name in ["text_encoder", transformer_name, "vae", "audio_vae"]:
        getattr(pipe, name).to("cuda:1" if name == "text_encoder" else "cuda:0")
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)

    def devices():
        return {
            n: str(next(getattr(pipe, n).parameters()).device)
            for n in ["text_encoder", transformer_name, "vae", "audio_vae"]
        }

    assert devices() == dict(
        text_encoder="cuda:1",
        **{transformer_name: "cuda:0"},
        vae="cuda:0",
        audio_vae="cuda:0",
    )
    return pipe

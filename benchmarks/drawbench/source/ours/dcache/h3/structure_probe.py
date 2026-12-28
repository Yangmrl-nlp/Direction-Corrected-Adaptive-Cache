"""Offline same-input native truth; never enters the approximate trajectory."""

from pathlib import Path
import torch


@torch.inference_mode()
def capture_structure(
    ctrl,
    block,
    native,
    h,
    temb,
    idx,
    rope,
    sa,
    q,
    correction,
    y_profile,
    anchor,
    args,
    kwargs,
):
    sel = ctrl.structure_tokens
    pp = {}

    def hook(name):
        def capture(module, inputs, value):
            pp[name] = value if name == "g" else value[:, sel]

        return capture

    handles = [
        module.register_forward_hook(hook(name))
        for name, module in [
            ("g", block.adaln_proj),
            ("A", block.attn),
            ("M", block.ff),
        ]
    ]
    try:
        native(h, temb, idx, rope, *args, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
    ga = pp["g"][2].index_select(0, idx[sel]).float()
    gm = pp["g"][5].index_select(0, idx[sel]).float()
    current = (ga * pp["A"].float() + gm * pp["M"].float())[0]
    pos = ctrl.structure_order_pos
    target = current - sa[pos]
    payload = dict(
        step=ctrl.i,
        t=ctrl.t,
        anchor=anchor["step"],
        case=ctrl.case,
        coords=ctrl.structure_coords.cpu(),
        split=ctrl.structure_split.cpu(),
        tokens=sel.cpu(),
        q=q[pos].float().cpu(),
        target=target.float().cpu(),
        original_correction=correction[pos].float().cpu(),
        input=h[0, sel].cpu(),
        anchor_input=anchor["structure_input"][0].cpu(),
        anchor_residual=sa[pos].float().cpu(),
        profile_target=y_profile.float().cpu(),
        sparse_native_target_relative_l2=float(
            (target[:64] - y_profile).norm() / target[:64].norm().clamp_min(1e-20)
        ),
        note="Native block20 evaluated at current approximate input; offline diagnostic only; split0 fit64, split1 same-time heldout512, split2 unseen-time heldout512.",
    )
    folder = Path(ctrl.structure_output)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(payload, folder / f"step_{ctrl.i:02d}.pt")
    ctrl.row["structure_probe"] = dict(
        native_extra_block_calls=1,
        samples=len(sel),
        offline_only=True,
        sparse_native_target_relative_l2=payload["sparse_native_target_relative_l2"],
    )

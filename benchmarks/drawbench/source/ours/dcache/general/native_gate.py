"""Experimental native residual-shell replay, without g_A/g_M extraction.

Record the actual ATen dependency graph of a native block. At a cache call,
walk backwards from the output, cutting dependencies at expensive token
matrix/attention operations. Replay the remaining native operations (including
time modulation and residual additions) with CURRENT block inputs. A fused
projection automatically hides its now-unneeded attention/MLP ancestors.

This is eager PyTorch instrumentation, not a serving/compilation framework.
The first full call pays an extra native block evaluation to populate the
discovered cuts. This setup cost must be recorded, never silently excluded.
"""

from dataclasses import dataclass
import weakref
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map, tree_flatten


@dataclass(frozen=True)
class Ref:
    slot: int


def tensors(tree):
    return [x for x in tree_flatten(tree)[0] if isinstance(x, torch.Tensor)]


def costly(func, outputs, channels):
    name = str(func)
    matrix = name in (
        "aten.mm.default",
        "aten.addmm.default",
        "aten.bmm.default",
        "aten.linear.default",
        "aten.matmul.default",
    )
    attention = any(
        s in name
        for s in ("flash_attention", "efficient_attention", "flash_attn", "fmha")
    )
    return (matrix or attention) and any(
        x.numel() >= 64 * channels for x in tensors(outputs)
    )


class Trace(TorchDispatchMode):
    def __init__(self, args, kwargs, channels):
        super().__init__()
        self.channels = channels
        self.registry = {}
        self.next_slot = 0
        self.constants = {}
        self.nodes = []
        self.producer = {}
        self.heavy_count = 0
        self.input_refs = []
        for x in tensors((args, kwargs)):
            self.input_refs.append(self.new(x))

    def new(self, x):
        slot = self.next_slot
        self.next_slot += 1
        self.registry[id(x)] = (weakref.ref(x), slot)
        return Ref(slot)

    def encode(self, x):
        if not isinstance(x, torch.Tensor):
            return x
        entry = self.registry.get(id(x))
        if entry is not None and entry[0]() is x:
            return Ref(entry[1])
        r = self.new(x)
        self.constants[r.slot] = x
        return r

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        encoded_args = tree_map(self.encode, args)
        encoded_kwargs = tree_map(self.encode, kwargs)
        out = func(*args, **kwargs)
        refs = tree_map(
            lambda x: self.new(x) if isinstance(x, torch.Tensor) else x, out
        )
        heavy = costly(func, out, self.channels)
        ordinal = self.heavy_count if heavy else None
        if heavy:
            self.heavy_count += 1
        index = len(self.nodes)
        node = dict(
            func=func, args=encoded_args, kwargs=encoded_kwargs, out=refs, heavy=ordinal
        )
        self.nodes.append(node)
        for r in tree_flatten(refs)[0]:
            if isinstance(r, Ref):
                self.producer[r.slot] = index
        return out


class Capture(TorchDispatchMode):
    def __init__(self, plan, storage):
        super().__init__()
        self.plan = plan
        self.storage = storage
        self.index = 0
        self.values = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if costly(func, out, self.plan.channels):
            wanted = self.plan.cuts.get(self.index)
            if wanted is not None:
                assert str(func) == wanted["name"], (
                    "operator sequence changed",
                    self.index,
                    str(func),
                    wanted["name"],
                )
                for i, slot in wanted["outputs"]:
                    value = tree_flatten(out)[0][i]
                    # Native low-precision cut outputs; cloning is essential
                    # when subsequent native kernels may reuse the storage.
                    self.values[slot] = value.detach().to(self.storage, copy=True)
            self.index += 1
        return out


class NativeGate:
    def __init__(self, original, storage="cuda:0", defer_setup=False):
        self.original = original
        self.storage = storage
        self.plan = None
        self.plans = {}
        self.cache = {}
        self.setup_evaluations = 0
        self.defer_setup = defer_setup

    def clear_cache(self):
        self.cache = {}

    def full(self, *args, **kwargs):
        setup = False
        inputs = tensors((args, kwargs))
        signature = tuple((tuple(x.shape), x.dtype, x.device.type) for x in inputs)
        self.plan = self.plans.get(signature)
        if self.plan is None:
            h = next(x for x in inputs if x.ndim == 3)
            trace = Trace(args, kwargs, h.shape[-1])
            with trace:
                reference = self.original(*args, **kwargs)
            trace.output = tree_map(trace.encode, reference)
            trace.input_signature = signature
            live = set()
            cut_slots = set()
            needed_constants = set()
            input_slots = {r.slot for r in trace.input_refs}

            def visit(tree):
                for r in tree_flatten(tree)[0]:
                    if not isinstance(r, Ref) or r.slot in input_slots:
                        continue
                    if r.slot in trace.constants:
                        needed_constants.add(r.slot)
                        continue
                    index = trace.producer[r.slot]
                    node = trace.nodes[index]
                    if node["heavy"] is not None:
                        cut_slots.add(r.slot)
                        continue
                    if index in live:
                        continue
                    assert not node["func"]._schema.is_mutable, (
                        "mutable residual shell",
                        node["func"],
                    )
                    live.add(index)
                    visit((node["args"], node["kwargs"]))

            visit(trace.output)
            trace.cuts = {}
            for slot in cut_slots:
                node = trace.nodes[trace.producer[slot]]
                wanted = trace.cuts.setdefault(
                    node["heavy"], dict(name=str(node["func"]), outputs=[])
                )
                position = next(
                    i
                    for i, r in enumerate(tree_flatten(node["out"])[0])
                    if isinstance(r, Ref) and r.slot == slot
                )
                wanted["outputs"].append((position, slot))
            assert cut_slots, (
                "No expensive token operation found; no acceleration possible"
            )
            trace.live = [trace.nodes[i] for i in sorted(live)]
            trace.constants = {
                k: v for k, v in trace.constants.items() if k in needed_constants
            }
            trace.registry = {}
            trace.nodes = []
            trace.producer = {}
            self.plan = trace
            self.plans[signature] = trace
            setup = True
            if self.defer_setup:
                # Discovery uses this already-scheduled real evaluation. The
                # next real evaluation populates the discovered cache cuts.
                self.cache = {}
                return reference, dict(
                    setup=True,
                    ready=False,
                    extra_evaluations=0,
                    cuts=len(trace.cuts),
                    shell_ops=len(trace.live),
                    cache_bytes=0,
                )
            self.setup_evaluations += 1
        capture = Capture(self.plan, self.storage)
        with capture:
            out = self.original(*args, **kwargs)
        assert capture.index == self.plan.heavy_count, (
            "heavy operator count changed",
            capture.index,
            self.plan.heavy_count,
        )
        assert len(capture.values) == sum(
            len(v["outputs"]) for v in self.plan.cuts.values()
        )
        self.cache = capture.values
        if setup:
            assert all(
                torch.equal(a, b) for a, b in zip(tensors(reference), tensors(out))
            ), "Tracing changed native full output"
        return out, dict(
            setup=setup,
            ready=True,
            extra_evaluations=int(setup),
            cuts=len(self.plan.cuts),
            shell_ops=len(self.plan.live),
            cache_bytes=sum(x.numel() * x.element_size() for x in self.cache.values()),
        )

    def replay(self, *args, **kwargs):
        p = self.plan
        assert p is not None and self.cache
        inputs = tensors((args, kwargs))
        actual_signature = tuple(
            (tuple(x.shape), x.dtype, x.device.type) for x in inputs
        )
        if actual_signature != p.input_signature:
            assert actual_signature in self.plans, (
                "Unseen input layout requires a real calibration",
                actual_signature,
                p.input_signature,
            )
            candidate = self.plans[actual_signature]
            by_cut = {
                (ordinal, spec["name"], position): self.cache[slot]
                for ordinal, spec in p.cuts.items()
                for position, slot in spec["outputs"]
            }
            required = {
                (ordinal, spec["name"], position)
                for ordinal, spec in candidate.cuts.items()
                for position, slot in spec["outputs"]
            }
            assert required == set(by_cut), (
                "Changed cache boundary requires a real evaluation"
            )
            self.cache = {
                slot: by_cut[(ordinal, spec["name"], position)]
                for ordinal, spec in candidate.cuts.items()
                for position, slot in spec["outputs"]
            }
            p = candidate
            self.plan = p
        device = inputs[0].device
        env = dict(p.constants)
        env.update({r.slot: x for r, x in zip(p.input_refs, inputs)})
        env.update({k: v.to(device) for k, v in self.cache.items()})

        def decode(x):
            return env[x.slot] if isinstance(x, Ref) else x

        # ATen inputs/explicit casts were recorded after native autocast. Do
        # not apply the outer model autocast policy a second time during replay.
        with torch.autocast(device_type=device.type, enabled=False):
            for node in p.live:
                out = node["func"](
                    *tree_map(decode, node["args"]), **tree_map(decode, node["kwargs"])
                )
                for r, x in zip(tree_flatten(node["out"])[0], tree_flatten(out)[0]):
                    if isinstance(r, Ref):
                        env[r.slot] = x
        return tree_map(decode, p.output)

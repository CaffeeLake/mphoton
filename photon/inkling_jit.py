"""Keep Inkling-2-Mini's experts packed (NVFP4 / MXFP8) inside transformers and
dequantize them just in time, per layer, per forward.

Why: transformers dequantizes the experts to bf16 on load (~49 GiB resident,
higher peak), which on this shared unified-memory GB10 triggered the kernel
OOM killer (see HANDOVER.md). Packed, the experts are ~14 GiB.

How:
  * ``install_packed_loading()`` monkeypatches the two conversion ops the HF
    loader applies to the expert tensors so that the packed source tensors are
    stashed on the GPU and a stride-0 placeholder (no memory) is handed to the
    model as the parameter.
  * ``attach_jit_experts(text_model)`` swaps every ``Inkling2LoopExperts`` to
    ``JITExperts``: the placeholders are dropped, the packed tensors become
    buffers, and ``forward`` dequantizes to temporary bf16 weights (Triton
    kernel, torch fallback), calls the stock dispatched forward (grouped_mm),
    and frees them. Under autograd the whole thing is wrapped in
    ``torch.utils.checkpoint`` so the temporary weights are not kept for the
    backward but recomputed.

Expert weights are frozen; only gradients w.r.t. the activations are needed.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # pragma: no cover
    HAVE_TRITON = False

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])

STASH: dict[str, dict] = {}
DEQUANT_BLOCK = 1024
DEQUANT_WARPS = 2
_installed = False


# --------------------------------------------------------------------------- loader patch
def install_packed_loading() -> None:
    """Patch transformers' loader so expert weights stay packed (call before from_pretrained)."""
    global _installed
    if _installed:
        return
    from transformers import core_model_loading as cml

    def dequant_convert(self, input_dict, source_patterns, target_patterns, model=None, full_layer_name=None, **kw):
        tensors = {k: (v[0] if isinstance(v, list) else v) for k, v in input_dict.items()}
        if len(tensors) == 1:                       # not a quantized expert tensor
            return {target_patterns[0]: next(iter(tensors.values()))}
        weight, scale, amax, denom = (tensors.get(p) for p in source_patterns)
        try:
            param = model.get_parameter(full_layer_name)
            dtype, device = param.dtype, param.device
        except Exception:
            dtype, device = torch.bfloat16, torch.device("cuda")
        if device.type == "meta":
            device = torch.device("cuda")
        E, rows = weight.shape[:2]
        cols = weight.shape[2] * 2 if amax is not None else weight.shape[2]
        if amax is not None:        # NVFP4: uint8 codes, fp8 block scales
            weight = weight.to(device=device, dtype=torch.uint8)
            scale = scale.to(device=device, dtype=torch.float8_e4m3fn)
        else:                       # MXFP8: fp8 values, ue8m0 (uint8) block scales
            weight = weight.to(device=device, dtype=torch.float8_e4m3fn)
            scale = scale.to(device=device, dtype=torch.uint8)
        STASH[full_layer_name] = {
            "weight": weight, "scale": scale,
            "amax": None if amax is None else amax.to(device).float(),
            "denom": None if denom is None else denom.to(device).float(),
            "shape": (E, rows, cols), "dtype": dtype,
        }
        placeholder = torch.zeros((), dtype=dtype, device=device).expand(E, rows, cols)
        return {target_patterns[0]: placeholder}

    orig_interleave = cml.Interleave.convert

    def interleave_convert(self, input_dict, source_patterns, target_patterns, **kw):
        tensor = next(iter(input_dict.values()))
        tensor = tensor[0] if isinstance(tensor, list) else tensor
        if tensor.dim() == 3 and all(s == 0 for s in tensor.stride()):
            return {target_patterns[0]: tensor}     # placeholder: nothing to interleave
        return orig_interleave(self, input_dict, source_patterns, target_patterns, **kw)

    cml.Inkling2LoopDequantizeExperts.convert = dequant_convert
    cml.Interleave.convert = interleave_convert

    # The loader casts every source tensor to the parameter dtype (bf16) before conversion, which
    # would double the packed bytes and turn the uint8 codes into bf16 numbers. A `None` entry in
    # the dtype plan makes `_materialize_copy` keep the stored dtype for these targets.
    from transformers.models.inkling2_loop import modeling_inkling2_loop as m
    orig_plan = m.Inkling2LoopPreTrainedModel._get_dtype_plan

    def dtype_plan(self, dtype):
        plan = orig_plan(self, dtype)
        plan.update({"mlp.experts.gate_up_proj": None, "mlp.experts.down_proj": None})
        return plan

    m.Inkling2LoopPreTrainedModel._get_dtype_plan = dtype_plan

    # `caching_allocator_warmup` pre-allocates the *bf16* model size (49 GiB) as a cache warm-up
    # before loading; with the loaded tensors on top the load peaked at 67 GiB and got the
    # process (and its neighbours) OOM-killed on this unified-memory machine. Disable it.
    import transformers.modeling_utils as mu
    mu.caching_allocator_warmup = lambda *a, **k: None
    _installed = True


# --------------------------------------------------------------------------- dequant kernels
if HAVE_TRITON:

    @triton.jit
    def _e2m1(nib):
        # nib: int in [0, 16): sign bit 3, exponent bits 2..1, mantissa bit 0
        sign = (nib >> 3) & 1
        e = (nib >> 1) & 3
        m = (nib & 1).to(tl.float32)
        mag = tl.where(e == 0, 0.5 * m, (1.0 + 0.5 * m) * tl.exp2((e - 1).to(tl.float32)))
        return tl.where(sign == 1, -mag, mag)

    @triton.jit
    def _e4m3(byte):
        # float8 e4m3fn stored as uint8: sign bit 7, exponent bits 6..3 (bias 7), mantissa bits 2..0
        sign = (byte >> 7) & 1
        e = (byte >> 3) & 15
        m = (byte & 7).to(tl.float32)
        mag = tl.where(e == 0, m * 0.015625, (1.0 + m * 0.125) * tl.exp2((e - 7).to(tl.float32)))
        return tl.where(sign == 1, -mag, mag)

    @triton.jit
    def _in_row(out_row, rows, INTERLEAVED: tl.constexpr):
        # checkpoint rows are [g0, u0, g1, u1, ...]; the model wants [g0, g1, ..., u0, u1, ...]
        if INTERLEAVED:
            half = rows // 2
            return tl.where(out_row < half, 2 * out_row, 2 * (out_row - half) + 1)
        else:
            return out_row

    @triton.jit
    def _nvfp4_kernel(w_ptr, s_ptr, f_ptr, out_ptr, rows, half_cols, n_sblk,
                      INTERLEAVED: tl.constexpr, BLOCK: tl.constexpr):
        # one program per (expert, output row, block of packed bytes); low nibble = even column
        e = tl.program_id(0)
        out_row = tl.program_id(1)
        cb = tl.program_id(2)
        in_row = _in_row(out_row, rows, INTERLEAVED)
        offs = cb * BLOCK + tl.arange(0, BLOCK)
        mask = offs < half_cols
        base = (e.to(tl.int64) * rows + in_row) * half_cols
        byte = tl.load(w_ptr + base + offs, mask=mask, other=0).to(tl.int32)
        sbase = (e.to(tl.int64) * rows + in_row) * n_sblk
        sc = _e4m3(tl.load(s_ptr + sbase + offs // 8, mask=mask, other=0).to(tl.int32)) * tl.load(f_ptr + e)
        vals = tl.interleave(_e2m1(byte & 15) * sc, _e2m1((byte >> 4) & 15) * sc)   # (2*BLOCK,) contiguous
        obase = (e.to(tl.int64) * rows + out_row) * (2 * half_cols)
        ooffs = cb * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
        tl.store(out_ptr + obase + ooffs, vals.to(tl.bfloat16), mask=ooffs < 2 * half_cols)

    @triton.jit
    def _mxfp8_kernel(w_ptr, s_ptr, out_ptr, rows, cols, n_sblk,
                      INTERLEAVED: tl.constexpr, BLOCK: tl.constexpr):
        e = tl.program_id(0)
        out_row = tl.program_id(1)
        cb = tl.program_id(2)
        in_row = _in_row(out_row, rows, INTERLEAVED)
        offs = cb * BLOCK + tl.arange(0, BLOCK)
        mask = offs < cols
        base = (e.to(tl.int64) * rows + in_row) * cols
        val = _e4m3(tl.load(w_ptr + base + offs, mask=mask, other=0).to(tl.int32))
        sbase = (e.to(tl.int64) * rows + in_row) * n_sblk
        sexp = tl.load(s_ptr + sbase + offs // 32, mask=mask, other=127).to(tl.int32)
        obase = (e.to(tl.int64) * rows + out_row) * cols
        tl.store(out_ptr + obase + offs, (val * tl.exp2((sexp - 127).to(tl.float32))).to(tl.bfloat16), mask=mask)


def dequant_torch(p: dict, interleaved: bool) -> torch.Tensor:
    """Reference / fallback dequantisation (chunked over experts to bound memory)."""
    weight, scale, amax, denom = p["weight"], p["scale"], p["amax"], p["denom"]
    E, rows, cols = p["shape"]
    out = torch.empty(E, rows, cols, dtype=p["dtype"], device=weight.device)
    lut = E2M1.to(weight.device)
    for s in range(0, E, 8):
        ex = slice(s, s + 8)
        bs = scale[ex].float()
        if amax is None:
            v = weight[ex].float().view(*bs.shape, 32) * torch.exp2(bs - 127)[..., None]
        else:
            codes = weight[ex].to(torch.int32)
            v = torch.stack((lut[(codes & 0xF).long()], lut[(codes >> 4).long()]), -1).view(*bs.shape, 16)
            v = v * bs[..., None] * (amax[ex] / denom)[:, None, None, None]
        out[ex] = v.reshape(-1, rows, cols).to(out.dtype)
    if interleaved:
        # de-interleave rows: [g0,u0,g1,u1,...] -> [g0,g1,...,u0,u1,...]
        out = out.view(E, rows // 2, 2, cols).transpose(1, 2).reshape(E, rows, cols)
    return out.contiguous()


def dequant(p: dict, interleaved: bool, use_triton: bool = True) -> torch.Tensor:
    weight = p["weight"]
    if not (HAVE_TRITON and use_triton and weight.is_cuda):
        return dequant_torch(p, interleaved)
    E, rows, cols = p["shape"]
    out = torch.empty(E, rows, cols, dtype=torch.bfloat16, device=weight.device)
    BLOCK = DEQUANT_BLOCK
    if p["amax"] is not None:                                # NVFP4
        half = weight.shape[2]
        fac = (p["amax"] / p["denom"]).contiguous()
        grid = (E, rows, triton.cdiv(half, BLOCK))
        _nvfp4_kernel[grid](weight, p["scale"].view(torch.uint8), fac, out, rows, half, p["scale"].shape[2],
                            INTERLEAVED=interleaved, BLOCK=BLOCK, num_warps=DEQUANT_WARPS)
    else:                                                    # MXFP8
        grid = (E, rows, triton.cdiv(cols, BLOCK))
        _mxfp8_kernel[grid](weight.view(torch.uint8), p["scale"], out, rows, cols, p["scale"].shape[2],
                            INTERLEAVED=interleaved, BLOCK=BLOCK, num_warps=DEQUANT_WARPS)
    return out


# --------------------------------------------------------------------------- module swap
def attach_jit_experts(text_model: nn.Module, use_triton: bool = True, verify_layers: int = 1) -> int:
    """Replace every experts module whose parameters are placeholders. Returns count."""
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts

    class JITExperts(Inkling2LoopExperts):
        def forward(self, hidden_states, top_k_index, top_k_weights):
            if torch.is_grad_enabled() and hidden_states.requires_grad:
                return checkpoint(self._jit_forward, hidden_states, top_k_index, top_k_weights, use_reentrant=False)
            return self._jit_forward(hidden_states, top_k_index, top_k_weights)

        def _jit_forward(self, hidden_states, top_k_index, top_k_weights):
            self.gate_up_proj = dequant(self._packed_gate_up, interleaved=True, use_triton=self._use_triton)
            self.down_proj = dequant(self._packed_down, interleaved=False, use_triton=self._use_triton)
            try:
                return Inkling2LoopExperts.forward(self, hidden_states, top_k_index, top_k_weights)
            finally:
                self.gate_up_proj = None
                self.down_proj = None

    count = 0
    for name, module in list(text_model.named_modules()):
        if not isinstance(module, Inkling2LoopExperts) or isinstance(module, JITExperts):
            continue
        keys = [k for k in STASH if k.endswith(name + ".gate_up_proj")]
        if not keys:
            continue
        gkey = keys[0]
        dkey = gkey[: -len("gate_up_proj")] + "down_proj"
        pg, pd = STASH.pop(gkey), STASH.pop(dkey)
        if count < verify_layers:
            ref = dequant_torch(pg, True)
            got = dequant(pg, True, use_triton)
            err = (ref.float() - got.float()).abs().max().item()
            assert err == 0.0 or err < 1e-2 * ref.float().abs().max().item(), f"dequant mismatch {err}"
            del ref, got
        del module._parameters["gate_up_proj"], module._parameters["down_proj"]
        module.gate_up_proj = None
        module.down_proj = None
        module._packed_gate_up = pg
        module._packed_down = pd
        module._use_triton = use_triton
        module.__class__ = JITExperts
        count += 1
    return count


def packed_bytes(text_model: nn.Module) -> int:
    total = 0
    for m in text_model.modules():
        for attr in ("_packed_gate_up", "_packed_down"):
            p = getattr(m, attr, None)
            if p is not None:
                total += sum(t.numel() * t.element_size() for t in (p["weight"], p["scale"]) if t is not None)
    return total

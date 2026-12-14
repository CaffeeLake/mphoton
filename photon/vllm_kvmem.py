"""(c) KV-level memory slots inside vLLM's Inkling2 attention (mPHOTON addition, 12-14).

vLLM's `Inkling2Attention._attention` runs FA4 for the prefill/verify path and gets back the
un-normalised attention output `out` and the per-(head, token) log-sum-exp `lse` of the real keys,
then `gate_sink` applies `sigmoid(gate) * sigmoid(lse - sink)`. Memory slots are a second softmax
partition: for the window's queries we compute `extra = q·K_mem/√d + bias` and `out_mem = softmax(extra)·V_mem`,
and merge exactly:

    lse' = logaddexp(lse, lse_mem),   out' = (out·e^{lse} + out_mem·e^{lse_mem}) / e^{lse'}

so the sink combination downstream sees the right total mass. No kernel change: the decode planner
is bypassed for batches that carry memory (windows are <= 32 tokens, so FA4 handles them as short
prefills), and everything else in the model is untouched.

The slots for a request are looked up by the request's position in the batch: `KVMemBatch` holds, per
physical layer, K/V (n_reqs, n_kv, S, hd) and bias (n_reqs, H, S); `md.query_start_loc` maps tokens to
requests. The engine side (`PhotonEngine`) sets the batch before each `step()` from the sub-requests it
knows are scheduled; requests without slots get a zero-mass row (bias = -inf).

Scope: vLLM's `Inkling2Attention` only (TP=1). Works under vLLM's piecewise CUDA graphs because
`Inkling2Attention._attention` is already marked `eager_break_during_capture` (the merge is a Python op
between two kernels inside that eager region). Do NOT force `enforce_eager=True`: on this stack the
eager path with mixed prompt_embeds batches hits a device-side index assert unrelated to this module
(HANDOVER 3w).
"""

from __future__ import annotations

import math

import torch

_batch = type("S", (), {"cur": None, "rows": {}, "spec": None, "debug": False, "debug_log": [], "bypass_decode": True})()
# rows: request id -> (K (L, n_kv, S, hd), V, bias (L, H, S)) registered by the engine; spec: shapes/device


class KVMemBatch:
    """Memory slots for the requests of one engine step, in scheduler order."""

    def __init__(self, keys: list[torch.Tensor], values: list[torch.Tensor], bias: list[torch.Tensor]):
        self.keys, self.values, self.bias = keys, values, bias          # per physical layer

    @staticmethod
    def from_rows(rows: list["tuple | None"], n_layers: int, n_kv: int, n_heads: int, hd: int, S: int, device, dtype):
        """rows[i] = (K (L, n_kv, S, hd), V (L, n_kv, S, hd), bias (L, H, S)) or None for request i."""
        n = len(rows)
        K = torch.zeros(n_layers, n, n_kv, S, hd, device=device, dtype=dtype)
        V = torch.zeros_like(K)
        B = torch.full((n_layers, n, n_heads, S), -1e4, device=device, dtype=torch.float32)
        for i, r in enumerate(rows):
            if r is not None:
                K[:, i], V[:, i], B[:, i] = r[0].to(dtype), r[1].to(dtype), r[2].float()
        return KVMemBatch([K[l] for l in range(n_layers)], [V[l] for l in range(n_layers)], [B[l] for l in range(n_layers)])


def set_batch(b: KVMemBatch | None):
    _batch.cur = b


def register_rows(req_id: str, rows):
    _batch.rows[req_id] = rows


def drop_rows(req_id: str):
    _batch.rows.pop(req_id, None)


def set_spec(n_layers, n_kv, n_heads, hd, S, device, dtype):
    _batch.spec = (n_layers, n_kv, n_heads, hd, S, device, dtype)


def _lookup(req_id: str):
    """vLLM may suffix the caller's request id ('<id>-<hash>'); match the registered id as a prefix."""
    r = _batch.rows.get(req_id)
    if r is not None:
        return r
    base = req_id.rsplit("-", 1)[0]
    return _batch.rows.get(base)


def _build_for(req_ids: list[str]) -> KVMemBatch | None:
    if _batch.spec is None or not _batch.rows:
        return None
    rows = [_lookup(r) for r in req_ids]
    if all(r is None for r in rows):
        return None
    return KVMemBatch.from_rows(rows, *_batch.spec)


def _layer_index(module) -> int:
    """Physical layer index from the attention module's prefix ('...layers.N.attn'); cached on the module."""
    idx = getattr(module, "_photon_layer", None)
    if idx is None:
        import re
        m = re.search(r"\.layers\.(\d+)\.", module.prefix + ".")
        idx = int(m.group(1)) if m else 0
        module._photon_layer = idx
    return idx


def merge_memory(module, md, q_clipped: torch.Tensor, out: torch.Tensor, lse: torch.Tensor, num_decode_tokens: int) -> None:
    """In place: fold the memory partition into FA4's (out, lse) for the non-decode tokens.

    q_clipped: (T, H, hd) the clipped/scaled queries the real attention used; out: (T', H, hd) fp32;
    lse: (H, T') fp32 natural log-sum-exp over the real keys; T' = T - num_decode_tokens.
    """
    b = _batch.cur
    if b is None or md is None:
        return
    l = _layer_index(module)
    K, V, bias = b.keys[l], b.values[l], b.bias[l]                      # (R, n_kv, S, hd), (R, H, S)
    R, n_kv, S, hd = K.shape
    H = out.shape[1]
    groups = H // n_kv
    # token -> request index for the non-decode tokens. Built from the *CPU* copy of query_start_loc
    # (`query_start_loc_cpu`), not the device tensor: the device copy is written by an async H2D that may
    # still be in flight when this runs (observed as sporadic index-out-of-bounds asserts), and the CPU
    # side is what the scheduler produced. Indices are clamped to the rows we have as a last guard.
    ql = getattr(md, "query_lens_cpu", None)                           # Inkling2AttentionMetadata keeps per-request query lens on CPU
    if ql is not None and len(ql):
        lens = torch.as_tensor(ql, dtype=torch.long)
    else:
        qsl_cpu = md.query_start_loc.detach().cpu()
        lens = (qsl_cpu[1:] - qsl_cpu[:-1]).clamp_min(0)
    if _batch.debug:
        qsl_dev = md.query_start_loc.detach().cpu()
        _batch.debug_log.append((lens.tolist(), (qsl_dev[1:] - qsl_dev[:-1]).tolist(), int(out.shape[0]), int(num_decode_tokens)))
    n_req = min(lens.shape[0], R)
    tok_req = torch.repeat_interleave(torch.arange(n_req), lens[:n_req].clamp_min(0))
    tok_req = tok_req[num_decode_tokens: num_decode_tokens + out.shape[0]]
    if tok_req.numel() == 0:
        return
    if tok_req.numel() < out.shape[0]:              # padded tokens beyond the real ones: no memory
        out_n = tok_req.numel()
        out, lse = out[:out_n], lse[:, :out_n]
    if int(tok_req.max()) >= R or int(tok_req.min()) < 0:       # host-side check: never launch an OOB gather
        return
    q_clipped = q_clipped[num_decode_tokens: num_decode_tokens + out.shape[0]]
    if q_clipped.shape[0] != out.shape[0]:
        return
    tok_req = tok_req.to(out.device, non_blocking=False)
    Kt = K[tok_req].repeat_interleave(groups, dim=1).to(torch.float32)   # (T', H, S, hd)
    Vt = V[tok_req].repeat_interleave(groups, dim=1).to(torch.float32)
    q = q_clipped.to(torch.float32)                                                            # (T', H, hd)
    logits = torch.einsum("thd,thsd->ths", q, Kt) * module.scaling + bias[tok_req]          # (T', H, S)
    lse_mem = torch.logsumexp(logits, dim=-1)                                                # (T', H)
    p = torch.exp(logits - lse_mem[..., None])
    out_mem = torch.einsum("ths,thsd->thd", p, Vt)                                          # (T', H, hd)
    lse_t = lse.t()                                                                           # (T', H)
    lse_new = torch.logaddexp(lse_t, lse_mem)
    w_real = torch.exp(lse_t - lse_new)[..., None]
    w_mem = torch.exp(lse_mem - lse_new)[..., None]
    out.mul_(w_real).add_(out_mem * w_mem)
    lse.copy_(lse_new.t())            # views into the caller's tensors: in-place writes land in the originals


def install(model_runner=None) -> None:
    """Patch vLLM's Inkling2Attention: bypass the decode planner when a memory batch is set, and merge the
    memory partition between FA4 and gate_sink. With ``model_runner`` given, also wrap its
    ``prepare_inputs`` so the per-step batch is assembled from the scheduled request ids automatically."""
    from vllm.models.inkling2.nvidia import attention as A

    if model_runner is not None and not getattr(model_runner, "_photon_kvmem", False):
        orig_prep = model_runner.prepare_inputs

        def prepare_inputs(*args, **kwargs):
            ib = orig_prep(*args, **kwargs)
            try:
                set_batch(_build_for(list(ib.req_ids[: ib.num_reqs])))
            except Exception:                      # never break the engine over the diagnostic path
                set_batch(None)
            return ib

        model_runner.prepare_inputs = prepare_inputs
        model_runner._photon_kvmem = True
    cls = A.Inkling2Attention
    if getattr(cls, "_photon_kvmem", False):
        return
    orig_plan = cls._plan_decode
    orig_fa4 = cls._fa4_attention

    def _plan_decode(self, md, num_tokens):
        if _batch.cur is not None and _batch.bypass_decode:
            return 0, 0, 0                       # everything through the LSE-exposing path
        return orig_plan(self, md, num_tokens)

    def _fa4_attention(self, md, kv_cache, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes):
        orig_fa4(self, md, kv_cache, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes)
        if _batch.cur is not None:
            num_decode_tokens = md.num_decode_tokens if num_decodes else 0
            merge_memory(self, md, q, out, lse, num_decode_tokens)

    cls._plan_decode = _plan_decode
    cls._fa4_attention = _fa4_attention
    cls._photon_kvmem = True

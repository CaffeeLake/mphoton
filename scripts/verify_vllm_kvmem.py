"""(c) check: vLLM with the memory-slot merge vs the HF backbone, same adapter, same prompt tokens.

Stage 1 (hf): greedy-generate 24 tokens with the kv4 adapter through PhotonModel.generate (HF, exact),
and save the first-token log-probs. Stage 2 (vllm): PhotonEngine on the same adapter, same prompt;
compare generated tokens and the first-token distribution. Run both stages in separate processes.

  .venv/bin/python scripts/verify_vllm_kvmem.py hf   models/mphoton-kv4
  .venv/bin/python scripts/verify_vllm_kvmem.py vllm models/mphoton-kv4
"""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from photon.data import load_corpus

stage, adapter = sys.argv[1], sys.argv[2]
prompt = load_corpus("val_en")[30000:30000 + 700].astype("int64").tolist()      # 700 = 43 full chunks + 12 known
N_NEW = 24
if stage == "hf":
    from photon.export import load_adapter
    from photon.inkling_hf import InklingHFBackbone
    from photon.model import PhotonModel
    cfg, weights, meta = load_adapter(adapter)
    kvm = {k[6:]: v for k, v in weights.items() if k.startswith("kvmem.")}
    bb = InklingHFBackbone(meta["base_model"], activation_checkpointing=False, lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha or None,
                           kv_slots=cfg.kv_slots, kv_rank=cfg.kv_rank, kv_mass=cfg.kv_mass, kv_latent_dim=cfg.dims[1])
    model = PhotonModel(cfg, bb); model.load_state_dict({k: v for k, v in weights.items() if not k.startswith("kvmem.")}, strict=False)
    if meta.get("lora_tensors"): bb.load_lora(meta["lora_tensors"])
    bb.kvmem.load_state_dict({k: v.float() for k, v in kvm.items()})
    for n, p in model.named_parameters():
        if not n.startswith("backbone."): p.data = p.data.cuda()
    model.eval()
    x = torch.tensor(prompt, device="cuda")[None]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        state, logits = model.prefill(x, "rec")
        lp0 = torch.log_softmax(logits[0].float(), -1)
        gen = model.generate(x, N_NEW, mode="rec", chunked=False)[0].tolist()
        # ablation: same window without memory slots (kv_slots off) -> how much do the slots matter here?
        model.cfg.kv_slots = 0
        _, logits_noslot = model.prefill(x, "rec")
        lp_noslot = torch.log_softmax(logits_noslot[0].float(), -1)
    top = lp0.topk(8)
    json.dump({"gen": gen, "top_ids": top.indices.tolist(), "top_lp": top.values.tolist(),
               "noslot_lp_at_top": lp_noslot[top.indices].tolist()}, open("/tmp/opencode/kvmem_hf.json", "w"))
    print("hf gen:", gen); print("hf top8 lp:", [round(v, 2) for v in top.values.tolist()])
    print("slot effect on top8 (lp with - without):", [round(a - b, 2) for a, b in zip(top.values.tolist(), lp_noslot[top.indices].tolist())])
else:
    from photon.engine import GenParams, PhotonEngine
    eng = PhotonEngine.from_adapter(adapter, max_num_seqs=4)
    assert eng.backbone.kvmem is not None, "engine did not build the KV-memory path"
    ref = json.load(open("/tmp/opencode/kvmem_hf.json"))
    seq = eng.generate([prompt], GenParams(max_tokens=N_NEW, ignore_eos=True))[0]
    print("vllm gen:", seq.generated); print("hf   gen:", ref["gen"])
    agree = sum(a == b for a, b in zip(seq.generated, ref["gen"]))
    print(f"token agreement {agree}/{N_NEW}; first divergence at", next((i for i, (a, b) in enumerate(zip(seq.generated, ref["gen"])) if a != b), None))
    # first-token distribution through the engine's backbone: candidate log-probs with the same prefix
    eng.pop(seq.req_id)
    x = torch.tensor(prompt, device="cuda")[None]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = eng.model.init_state(x, "rec")
        prefix = eng.model.token_prefix(state)[0].to(eng.backbone.model_dtype).cpu()
        rows = eng.backbone.kvmem_rows(eng.model._cond1(state)[0])
    known = eng.model.open_chunk_tokens(state)[0].tolist()
    bb = eng.backbone; R1 = eng.R1
    cands = ref["top_ids"]
    reqs = []
    for c in cands:
        emb = torch.cat([prefix, torch.zeros(len(known) + 1, prefix.shape[1], dtype=prefix.dtype)])
        reqs.append({"prompt_embeds": emb, "prompt_token_ids": [0] * R1 + known + [c], "prompt_is_token_ids": [False] * R1 + [True] * (len(known) + 1)})
    sp = bb.SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False)
    # register rows for these ad-hoc requests: ids are assigned by vLLM; use a broadcast row for all
    bb.vllm_kvmem._batch.rows.clear()
    orig_build = bb.vllm_kvmem._build_for
    bb.vllm_kvmem._build_for = lambda ids: bb.vllm_kvmem.KVMemBatch.from_rows([rows] * len(ids), *bb.vllm_kvmem._batch.spec)
    outs = bb.llm.generate(reqs, sp, use_tqdm=False, lora_request=bb.lora_request)
    bb.vllm_kvmem._build_for = orig_build
    vl = [o.prompt_logprobs[-1][c].logprob for o, c in zip(outs, cands)]
    print("hf   top8 lp:", [round(v, 2) for v in ref["top_lp"]])
    print("vllm top8 lp:", [round(v, 2) for v in vl])
    print("max |hf - vllm|:", round(max(abs(a - b) for a, b in zip(ref["top_lp"], vl)), 3), "| slot effect in hf:", [round(a - b, 2) for a, b in zip(ref["top_lp"], ref["noslot_lp_at_top"])])

"""vLLM hidden-state capture (llm_encoder path) vs the HF backbone on the same latent rows.
Run when the GPU is free (needs both engines sequentially): HF first, then vLLM."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.manual_seed(0)
lat = [torch.randn(n, 2304, dtype=torch.bfloat16) * 0.05 for n in (5, 9)]      # embedding-scale latents
if sys.argv[1] == "hf":
    from photon.inkling_hf import InklingHFBackbone
    bb = InklingHFBackbone("../Inkling-2-Mini-Uncensored-V1", activation_checkpointing=False)
    with torch.no_grad():
        outs = [bb.decode(l.cuda()[None])[0].float().cpu() for l in lat]
    torch.save(outs, "/tmp/opencode/llmenc_hf.pt"); print("saved hf", [o.shape for o in outs])
else:
    from photon.inkling_vllm import InklingVLLMBackbone
    bb = InklingVLLMBackbone("../Inkling-2-Mini-Uncensored-V1", max_model_len=256, max_num_seqs=8, kv_headroom_gib=4)
    outs = bb._hidden_for_embeds(lat)
    ref = torch.load("/tmp/opencode/llmenc_hf.pt")
    for o, r in zip(outs, ref):
        o = o.float().cpu(); print("shape", tuple(o.shape), "max|vllm-hf|", (o - r).abs().max().item(), "cos", torch.nn.functional.cosine_similarity(o, r, dim=-1).min().item())
    # cache path: step-wise == one-shot
    c = bb.new_cache(); a = bb.decode_step(lat[0][:3].cuda()[None], c); b = bb.decode_step(lat[0][3:].cuda()[None], c)
    print("stepwise vs oneshot max diff", (torch.cat([a, b], 1)[0].float().cpu() - outs[0].float().cpu()).abs().max().item())

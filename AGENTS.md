# Working notes for agents in this repo

## Environment

- Python venv: `.venv` (uv-managed, CPython 3.13, aarch64). Run everything with
  `.venv/bin/python`. Install with `uv pip install --python .venv/bin/python <pkg>`.
- torch 2.14.1+cu130, transformers 5.26.0 (has `inkling2_loop`), accelerate,
  safetensors, datasets, pytest.
- GPU: one NVIDIA GB10 (unified memory, ~121 GiB total). Another process (an
  sglang server with `--sleep-on-idle`) lives on the same machine and holds
  ~32 GiB; `torch.cuda.mem_get_info` under-reports free memory because page cache
  counts as used. ~70 GiB is actually allocatable. Loading Inkling-2-Mini in bf16
  takes ~52 GiB (the NVFP4 experts are dequantised to bf16 on load). Do not run
  two Inkling processes at once.
- Model under test: `../Inkling-2-Mini-Uncensored-V1` (`Inkling2LoopForConditionalGeneration`,
  24 layers of which 6–17 run 3 passes, 128-expert MoE, no RoPE, no residual stream).
  Load with `AutoModelForImageTextToText`, never `AutoModelForCausalLM`. The
  "Unknown quantization type, got modelopt" warning is benign.

## Conventions

- Keep the four docs current: `README.md` (what/how), `PLANS.md` (plan + status
  per item), `HANDOVER.md` (results, numbers, traps — a later measurement voids an
  earlier one), `AGENTS.md` (this file).
- Commit freely, small commits, message in imperative mood.
- Tests: `.venv/bin/python -m pytest tests -q` (CPU, tiny config, < 1 min).
- Never use `model.generate` of HF for the PHOTON path; the local decoder is
  driven through `inputs_embeds` + an explicit `DynamicCache`.
- Chunk-size invariants: sequence length used for training must be divisible by
  `prod(C_l)`; `data.py` pads/truncates to guarantee it.

## Where things are

- Paper text (HTML dump) lives in the opencode tool-output cache, not in the repo;
  re-fetch `https://arxiv.org/html/2512.20687v2` if needed.
- Sibling project `../transformers/` has user scripts for Inkling-2-Mini
  (`chips.py` has a working loader and a batched-experts monkeypatch for decode).

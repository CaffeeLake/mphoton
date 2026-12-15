# Working notes for agents in this repo (mPHOTON = PHOTON-modoki)

- Naming: the code here is **mPHOTON (PHOTON-modoki)**, never "PHOTON" (that is the
  paper / Fujitsu's implementation). Use "PHOTON" only when referring to the paper's method.
- `LICENSE` is not OSS: verification-only, personal use; keep it that way in every doc.

## Environment

- Python venv: `.venv` (uv-managed, CPython 3.13, aarch64). Run everything with
  `.venv/bin/python`. Dependencies are declared in `pyproject.toml` and pinned in
  `uv.lock`; reproduce with `uv sync --extra serve --torch-backend=cu130` followed by
  `.venv/bin/vllm download-kernels` (flashinfer JIT caches / cubins come from there, not
  from uv, and are intentionally absent from the lock). Adding a package: edit
  `pyproject.toml`, then `uv lock` (`uv pip install` alone leaves the lock stale).
  `pyproject.toml` carries loose specs only (versions are the lock's job; `uv lock --upgrade` to
  move them). Exception: vLLM is given as a per-commit nightly wheel URL in `[tool.uv.sources]`,
  because the nightly index lists only its newest build, so the URL is the only re-resolvable
  reference; its `transformers<5.26` / `torch==2.14.0` / `numpy<2.5` bounds are replaced by lower
  bounds in `override-dependencies`.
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

- **Every long-running script prints progress and an ETA** (user request):
  `photon/progress.py` (`Progress`) writes `[12/400 3.0% | 14.2 s/it | elapsed 2m50s | eta 1h32m | done ~04:05]`
  lines to the log at every log interval. Training additionally logs `eta` /
  `eta_clock` in `log.jsonl`. Use it in train.py, eval.py, bench.py and any
  new script; a log without an ETA is a bug.

- Keep the four docs current: `README.md` (what/how), `PLANS.md` (plan + status
  per item), `HANDOVER.md` (results, numbers, traps — a later measurement voids an
  earlier one), `AGENTS.md` (this file).
- Commit freely, small commits, message in imperative mood.
- Tests: `.venv/bin/python -m pytest tests -q` (CPU, tiny config, < 1 min).
- Never `pkill -f <pattern>` with a pattern that appears in your own shell command line (it kills the shell and everything after it); kill by pid.
- Never use `model.generate` of HF for the PHOTON path; the local decoder is
  driven through `inputs_embeds` + an explicit `DynamicCache`.
- Chunk-size invariants: sequence length used for training must be divisible by
  `prod(C_l)`; `data.py` pads/truncates to guarantee it.

## Backbones: when to use which

- **transformers (bf16, ~52 GiB)**: training and any path that needs gradients
  (`photon/inkling_hf.py`). Backprop goes *through* the frozen LLM to reach the
  converter, so the LLM must be an autograd-able `nn.Module`.
- **vLLM (NVFP4 packed, ~20 GiB)**: inference benchmarks and the vanilla
  baseline (`photon/inkling_vllm.py`). In-process engine
  (`VLLM_ENABLE_V1_MULTIPROCESSING=0`), `enable_prompt_embeds=True` with the
  Inkling2 `raise` patched out, `attention_backend="TRITON_ATTN"`, no vision
  tower. Reference for engine knobs: `../transformers/capture_with_vllm.py`,
  `../transformers/model_loading.py` (`vllm_utilization`, `build_max_memory`,
  unified-memory handling). `chips.py` there is unmaintained; do not copy it.
- Never have the transformers copy and the vLLM copy of the LLM resident at the
  same time (52 + 20 + 32 neighbour > what is allocatable).

## Queues and GPU discipline

- One GPU, one training process at a time; chain work with `scripts/queue_*.sh` (wait on a pid,
  then train -> export -> probe -> longeval). Every queue logs to `runs/queue_*.log`.
- Memory check before any load: `MemAvailable` in `/proc/meminfo` (not `torch.cuda.mem_get_info`).
- Size vLLM's KV pool explicitly (`kv_cache_memory_bytes`, <= ~48 GiB here); `gpu_memory_utilization`
  alone under-provisions it on this unified-memory machine.
- Do not force `enforce_eager=True` for the vLLM backbone: the eager path with mixed
  `prompt_embeds` batches hits a device-side index assert (HANDOVER 3w). Piecewise graphs work.
- vLLM suffixes request ids with a hash; match registered ids by prefix (`vllm_kvmem._lookup`).
- `PhotonEngine` must not synchronise with the GPU between vLLM steps (async scheduling has the next
  forward in flight; a device tensor from a Python list is a sync). Ids stay on the host until a chunk
  closes. Validate engine changes by hierarchy-state equality, not by generated tokens (vLLM's batched
  decode is not run-to-run deterministic). Benchmark with distinct prompts (MoE expert reuse).
- Activation-checkpoint recompute runs on the autograd thread: any state the attention function
  reads must be process-global, not thread-local (`photon/kvmem.py`).

## Release

- Code: `https://github.com/CaffeeLake/mphoton`; adapter: `Uniboshi/Inkling-2-Mini-Uncensored-V1-mPHOTON-Preview1`
  (= `models/mphoton-kv2`; its README is the HF model card, front matter included). Never upload the `base`
  symlink (`hf upload --exclude base`); the base model is downloaded separately and found via the symlink or
  `MPHOTON_BASE_MODEL` (`photon/export.py:load_adapter`).

## Where things are

- Paper text (HTML dump) lives in the opencode tool-output cache, not in the repo;
  re-fetch `https://arxiv.org/html/2512.20687v2` if needed.
- Sibling project `../transformers/` has user scripts for Inkling-2-Mini
  (`model_loading.py`, `capture_with_vllm.py`, `benchmark_refusal.py` are the maintained references).
- External re-implementations read for design (no code reuse): clones under `/tmp/opencode/`
  (not persistent); findings in HANDOVER 3m / 3s.

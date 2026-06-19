# dcu-bench

A [Claude Code](https://claude.com/claude-code) skill that benchmarks large-language-model
inference on **Hygon DCU** (海光 DCU) accelerators end-to-end: SSH into the server, size an
OOM-safe test matrix, deploy vLLM, run input-length & concurrency sweeps, and generate a
Chinese test report (DOCX) with terminal-style screenshots and charts.

Built and hardened against real multi-card Hygon DCU vLLM runs under vLLM 0.9.2
(Hygon DTK 25.04.2).

---

## What it does

```
SSH → env + idle baseline → preflight OOM-safe matrix → deploy vLLM (TP)
    → functional verify → warmup-discard → input-length & concurrency benchmarks
    → render screenshots/charts → Type-B test report DOCX → restore original container
```

Two complementary studies:

- **Input-length sweep** (1K–64K, single concurrency, fixed output): isolates prefill cost
  (TTFT) and proves decode latency (TPOT) is context-independent.
- **Concurrency matrix** (fixed inputs × concurrency ladder): measures batching throughput
  scaling and finds the KV-cache capacity ceiling.

## Why it exists

DCU inference benchmarking has sharp edges that waste hours if you hit them blind. This skill
encodes the fixes:

| Trap | Fix baked in |
|------|--------------|
| `"no ROCm-capable device is detected"` crash | mount `/opt/hyhal`, `--security-opt label=disable`, set `LD_LIBRARY_PATH` |
| Context beyond model native (e.g. a 32K-native model) | `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` (perf metrics stay valid) |
| Engine OOM at high concurrency × long input | **preflight** computes the safe matrix *before* running |
| TTFT collapses on repeated runs | per-block `--seed` + `--random-range-ratio 1.0` for clean cold TTFT |
| `max-num-seqs` / `max-num-batched-tokens` too small | sane defaults that don't cap throughput |
| Air-gapped tokenizer download timeout | `--tokenizer <local>` + `HF_HUB_OFFLINE=1` |

## Preflight — avoid OOM before you launch

`preflight.py` computes the KV-cache token budget and an OOM-safe `(input × concurrency)`
feasibility matrix. Use the model's `config.json` for a pre-launch estimate, or vLLM's
startup-log `GPU KV cache size: N tokens` for the ground-truth gate.

```bash
# Ground-truth gate (after the server is up):
python3 preflight.py --kv-tokens 228864 --output-len 512 \
  --inputs 1024,2048,4096,8192,16384,32768,65536 --concs 1,4,8
```

```
KV token budget : 228,864  (vLLM startup log (ground truth))
Usable (×0.9)   : 205,977 tokens
Suggested --max-model-len: 66048

Max safe concurrency per input length:
  input   8192 : conc <= 23
  input  32768 : conc <= 6
  input  65536 : conc <= 3

Feasibility matrix (✓ fits / ✗ over budget):
  input \ conc |    1    4    8
         8192  |  ✓    ✓    ✓
        32768  |  ✓    ✓    ✗
        65536  |  ✓    ✗    ✗
```

Rule of thumb: `max_safe_conc(input) = floor(KV_tokens × 0.9 / (input + output))`.

## Install

Drop the folder into your Claude Code skills directory:

```bash
git clone https://github.com/lutianshu824/dcu-bench.git ~/.claude/skills/dcu-bench
```

Register the trigger in `~/.claude/CLAUDE.md`:

```markdown
# dcu-bench
- **dcu-bench** (`~/.claude/skills/dcu-bench/SKILL.md`) - SSH into a Hygon DCU server,
  deploy vLLM, run benchmarks, generate a test report. Trigger: `/dcu-bench`
When the user types `/dcu-bench`, invoke the Skill tool with `skill: "dcu-bench"` first.
```

Then in Claude Code: `/dcu-bench` and provide the server/model parameters when asked.

## Requirements

- A Hygon DCU server reachable over SSH, with Docker and the official
  `vllm` image from `harbor.sourcefind.cn` (DTK/DAS runtime).
- `sshpass` on the client (`brew install hudochenkov/sshpass/sshpass`).
- Python 3 with PIL + matplotlib for screenshot/chart rendering.
- The companion [`test-report`](#) skill for DOCX generation (Type-B report schema).

## Pipeline

| Phase | Step |
|-------|------|
| 0 | Collect parameters (single model or a list) |
| 1 | Environment discovery + idle hy-smi baseline |
| 1.5 | **Preflight** — derive `max-model-len`, OOM-safe matrix |
| 2 | Save displaced container spec, launch tuned vLLM (TP) |
| 3 | Functional verification |
| 4 | Dataset choice (`random` controlled, or `sharegpt` real-world) |
| 5 | Warmup-discard → input-length & concurrency studies → peak hy-smi |
| 6 | Derived metrics; flag partial runs |
| 7 | Render terminal screenshots + tables + charts (PIL/matplotlib) |
| 8 | Build `data.json` → generate report DOCX |
| 9 | Restore the original container |

Supports **multi-model mode** — loop the studies per model and emit a cross-model
comparison table.

## ModelZoo vLLM mode

`dcu-bench-modelzoo --backend vllm` is the inventory/profile path for benchmarking ModelZoo
repositories that already provide a vLLM backend. It starts by generating profiles from the
`dcu-modelzoo` snapshot, then feeds confirmed text-generation candidates into the normal
multi-model pipeline.

```bash
scripts/dcu-bench-modelzoo --backend vllm \
  --out profiles/modelzoo_vllm_profiles.json \
  --markdown profiles/modelzoo_vllm_profiles.md
```

The profile generator separates:

- `ready_for_text_bench` — can use the current random/sharegpt text-generation workload.
- `needs_multimodal_workload` — vLLM repo exists, but the model is VL/vision/omni-style.
- `unsupported_by_text_bench` — embedding/rerank/reward/OCR/speech/TTS-style repos.

Before running a model, confirm its generated `model_path`, `weights_gb`, `tp_size`, and any
`extra_vllm_args`. The script intentionally does not assume a ModelZoo repo path is the local
weight path.

### Update notes — 2026-06-19

Added the first `dcu-bench-modelzoo --backend vllm` implementation:

- Discovers ModelZoo `_vllm` repositories from the `dcu-modelzoo` snapshot or live GitLab API.
- Generates JSON/Markdown profiles under `profiles/`.
- Classifies vLLM repos by benchmark readiness instead of assuming all are text-generation.
- Current snapshot result: 589 ModelZoo repos, 93 vLLM repos, 74 text-generation candidates,
  4 multimodal candidates, and 15 non-text workload candidates.

The 74 `ready_for_text_bench` models are listed in
`profiles/modelzoo_vllm_text_profiles.json`. They still require local weight-path, `weights_gb`,
`tp_size`, and model-specific vLLM argument confirmation before an actual benchmark run.

## Notes

- Examples use `<SERVER_IP>` / `<SSH_PASS>` placeholders. Never commit real credentials;
  the skill passes the password via the `SSHPASS` env var, never to a file.
- Tuned for Hygon BW-series cards but the methodology (KV-budget gating, prefill/decode
  separation, concurrency scaling) is hardware-agnostic — adjust the device mounts and
  image for other vLLM-on-ROCm targets.

## License

MIT

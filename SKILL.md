# DCU 推理性能测试 Skill

**Trigger**: `/dcu-bench`
**Purpose**: SSH into 海光 DCU server → assess env + idle baseline → preflight OOM-safe matrix → deploy vLLM → input-length & concurrency benchmarks (warmup-discarded, cold-TTFT clean) → render screenshots → generate Type B test report DOCX → restore original container.

**ModelZoo vLLM mode**: use `scripts/modelzoo_vllm_profiles.py` when the user asks to benchmark
ModelZoo LLMs with `dcu-bench-modelzoo --backend vllm`. This mode inventories ModelZoo `_vllm`
repositories, classifies the workload, and generates per-model profiles for the normal dcu-bench
pipeline. It does not assume every vLLM repo is runnable as text generation.

---

## Step 0 — Collect Parameters

Ask user for any missing params before starting:

| Param | Example | Notes |
|-------|---------|-------|
| `SERVER_IP` | `<SERVER_IP>` | SSH target |
| `SSH_USER` | `root` | |
| `SSH_PASS` | `<SSH_PASS>` | Never write to file; use `SSHPASS` env var |
| `MODELS` | *list* | One or more models to test. Each entry = `{MODEL_PATH, MODEL_SERVED_NAME, MODEL_DISPLAY, WEIGHTS_GB}`. Single model = list of one. See **Multi-Model Mode**. |
| `MODEL_PATH` | `/models/large-llm` | In-container path to model weights (per model) |
| `MODEL_SERVED_NAME` | `llm-bench` | Arbitrary alias for `--served-model-name` (per model) |
| `MODEL_DISPLAY` | `Large-LLM-Instruct` | Human name for report (per model) |
| `CARD_TYPE` | *auto* | **Auto-detected in Phase 1** via `rocm-smi --showproductname` (Card Series). NEVER hardcode — a wrong value silently mislabels the whole report (title/platform/filename). BW150 / BW100 / BW1000 / BW1100 / K100AI / Z100 / etc. Override only if detection is unavailable. |
| `TP_SIZE` | `4` | Number of DCU cards = tensor-parallel-size |
| `MAX_MODEL_LEN` | *auto* | **Do not hand-pick.** Phase 1.5 preflight derives it = max(planned input) + output_len (+ small headroom). Only override if the task fixes a specific context window. |
| `MODEL_NATIVE_CTX` | *auto* | Read from config.json `max_position_embeddings` by preflight. If derived MAX_MODEL_LEN exceeds it, preflight flags it → set `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` |
| `OUTPUT_LEN` | `512` | Fixed decode length for the sweeps |
| `VLLM_IMAGE` | `harbor.sourcefind.cn:5443/dcu/admin/base/vllm:0.9.2-ubuntu22.04-dtk25.04.2-1226-das1.7-py3.10-20251226` | Pull from harbor.sourcefind.cn |
| `CONTAINER_NAME` | `vllm-bench` | Docker container name for this bench run |
| `CONCURRENCIES` | `1 8 32 64 128` | Standard ladder; reduce max if VRAM constrained |
| `MODELZOO_PROFILE` | `profiles/modelzoo_vllm_profiles.json` | Optional. Generated profile payload for ModelZoo vLLM mode. |

SSH helper (reuse throughout):
```bash
SSH_CMD="SSHPASS=$SSH_PASS sshpass -e ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 $SSH_USER@$SERVER_IP"
```

Output directory: `~/outputs/test-report-<CARD_TYPE>x<TP_SIZE>-<MODEL_SHORT>/`

---

## Phase 0.5 — ModelZoo vLLM Inventory Mode

Use this before Step 0 when the user asks for `dcu-bench-modelzoo --backend vllm` or wants
to benchmark all ModelZoo vLLM LLMs.

Generate a profile payload from the installed `dcu-modelzoo` snapshot:
```bash
scripts/dcu-bench-modelzoo --backend vllm \
  --out profiles/modelzoo_vllm_profiles.json \
  --markdown profiles/modelzoo_vllm_profiles.md
```

Useful filters:
```bash
# Only text-generation candidates that can use the current random/sharegpt workload.
scripts/dcu-bench-modelzoo --backend vllm --task text-generation \
  --out profiles/modelzoo_vllm_text_profiles.json

# Use a freshly fetched ModelZoo list instead of the local snapshot.
scripts/dcu-bench-modelzoo --backend vllm --live \
  --out profiles/modelzoo_vllm_profiles.json
```

Profile statuses:

| Status | Meaning | Action |
|---|---|---|
| `ready_for_text_bench` | vLLM repo appears to be text generation/chat | Run Phases 1.5-9 after confirming `model_path`, `weights_gb`, and `tp_size`. |
| `needs_multimodal_workload` | vLLM repo is VL/vision/omni-style | Do not run the text random/sharegpt benchmark; add a multimodal workload first. |
| `unsupported_by_text_bench` | embedding/rerank/reward/OCR/speech/TTS-like repo | Keep in inventory, but exclude from text-generation reports. |

Before launching each selected model, confirm or edit these fields in the profile:
- `model_path`: in-container path to local weights; the script only guesses `/models/<served-name>`.
- `weights_gb`: required for pre-launch KV estimate.
- `tp_size`: required for container launch and report naming.
- `extra_vllm_args`: model-specific flags, quantization args, or trust-remote-code exceptions.

Then map each profile into `MODELS` and run normal multi-model mode sequentially. For a broad
ModelZoo report, cap the shared test matrix at the smallest successful KV budget so cross-model
numbers stay comparable.

---

## Phase 1 — Environment Discovery

```bash
# GPU cards — IDLE BASELINE (capture before launching bench; save the numbers)
$SSH_CMD "hy-smi"   # or: docker exec <any-dcu-container> hy-smi

# DCU MODEL — AUTO-DETECT card type (NEVER hardcode CARD_TYPE; a wrong model silently
# mislabels the entire report). rocm-smi only works INSIDE a DTK container — host returns empty.
$SSH_CMD "docker exec <any-dcu-container> rocm-smi --showproductname"   # Card Series = the model
$SSH_CMD "docker exec <any-dcu-container> rocm-smi --showmeminfo vram"  # per-card VRAM (→ GB)
CARD_TYPE=$(SSHPASS=$SSH_PASS sshpass -e ssh -o StrictHostKeyChecking=no $SSH_USER@$SERVER_IP \
  "docker exec <any-dcu-container> rocm-smi --showproductname" \
  | awk -F: '/Card Series/{gsub(/ /,"",$NF); print $NF; exit}')   # e.g. BW150

# CPU + server model (→ report hardware.cpu / hardware.server)
$SSH_CMD "lscpu | grep -E 'Architecture|^CPU\(s\)|Model name|Socket|Core\(s\) per|Thread\(s\) per|NUMA node'"
$SSH_CMD "cat /sys/class/dmi/id/product_name"   # server model

# Card-to-card INTERCONNECT (XGMI direct vs PCIe/switch — sets the multi-card scaling ceiling)
$SSH_CMD "docker exec <any-dcu-container> rocm-smi --showtopotype"   # XGMI or PCIE per HCU pair
$SSH_CMD "lspci -d 1d94: -vvnn 2>/dev/null | grep -m1 'LnkSta:'"     # PCIe gen/width if PCIe-linked

# Storage layout
$SSH_CMD "lsblk"

# Network interfaces
$SSH_CMD "ip -br a"

# Running containers (check what's already deployed)
$SSH_CMD "docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'"

# Model weight files
$SSH_CMD "ls -lh $MODEL_PATH"
```

**Record the idle hy-smi numbers** (per-card power W, temp °C, VRAM%) — Phase 5 captures
a matching peak sample under load, and the report shows the idle→peak delta (proves the
cards actually worked, not one ambiguous snapshot).

Note existing container names — stop them before launching bench (both use GPUs).

Render ENV screenshots:
- `ENV-01_hy-smi.png` — GPU status. Render TWO panels: idle baseline (here) + peak under load (Phase 5), side by side, with the delta annotated.
- `ENV-02_lsblk.png` — storage layout
- `ENV-03_ip.png` — network
- `ENV-04_lscpu.png` — CPU info (`lscpu`)
- `ENV-05_dcu-model.png` — **DCU model verification** (`rocm-smi --showproductname` + VRAM). Proves the exact card model the report claims — **mandatory**; this is the screenshot that catches a wrong CARD_TYPE before it ships.

---

## Phase 1.5 — Preflight Capacity (avoid OOM)

Compute the OOM-safe test matrix BEFORE benchmarking. Two stages:

**Pre-launch estimate** (size `--max-model-len` and TP before starting the container):
```bash
python3 ~/.claude/skills/dcu-bench/preflight.py \
  --config $MODEL_PATH/config.json --weights-gb <GB> \
  --vram-gb <per-card-GB> --tp $TP_SIZE --gpu-util 0.92 \
  --output-len 512 --safety 0.6
```
Reads `num_hidden_layers / num_key_value_heads / head_dim / max_position_embeddings`
from config.json, computes KV bytes/token and a feasibility matrix. The computed
budget OVERESTIMATES ~25-35% (vLLM activation/graph/fragmentation overhead) — use
`--safety 0.6` here, it's planning only. It also prints the suggested `--max-model-len`
(= longest input + output) and flags when inputs exceed native context.

From its output, set two launch params (don't hand-pick them):
- `MAX_MODEL_LEN` = the printed "Suggested --max-model-len" (= longest input + output).
- `VLLM_ALLOW_LONG` = 1 iff preflight flagged inputs beyond native context.

**Ground-truth gate** (after launch, before benchmarking): copy the startup-log line
`GPU KV cache size: N tokens` and re-run with the real number:
```bash
python3 ~/.claude/skills/dcu-bench/preflight.py --kv-tokens N --output-len $OUTPUT_LEN \
  --inputs 1024,2048,4096,8192,16384,32768,65536 --concs 1,4,8
```
Run ONLY the ✓ combos. Mark ✗ combos `超容量` in the report (don't attempt them —
over-subscription preempts heavily or terminates the engine). Rule of thumb:
`max_safe_conc(input) = floor(KV_tokens × 0.9 / (input + output))`.

---

## Phase 2 — Deploy vLLM Bench Container

**Save the displaced container's spec first** (for Phase 9 restore), then stop it:
```bash
# Persist full run spec of whatever currently holds the GPU
$SSH_CMD "docker inspect <existing_name> > /tmp/<existing_name>.spec.json 2>/dev/null; \
  docker inspect <existing_name> --format 'IMAGE={{.Config.Image}}{{println}}CMD={{json .Config.Cmd}}{{println}}BINDS={{json .HostConfig.Binds}}{{println}}DEVICES={{json .HostConfig.Devices}}' 2>/dev/null"
# Then stop (keep it — don't rm — so `docker start` can revive it)
$SSH_CMD "docker stop <existing_name> 2>/dev/null"
```
Record the printed IMAGE/CMD/BINDS/DEVICES into the local report dir as `original_container.spec` — Phase 9 needs them if the original was `rm`-ed.

**CRITICAL — required mounts/flags for 海光 DCU** (omitting `/opt/hyhal` → `"no ROCm-capable device is detected"` crash):
- `-v /opt/hyhal:/opt/hyhal:ro` — 海光 HAL runtime libs (libhsa-runtime64.so, libhydmi.so)
- `--security-opt label=disable`
- `export LD_LIBRARY_PATH=/opt/dtk/.hyhal/rocm_smi/lib:$LD_LIBRARY_PATH && ldconfig` before `vllm serve`
- Inspect a known-good container to copy its exact mounts: `docker inspect <existing> --format '{{json .HostConfig.Binds}}'`

Write the launch as a **remote script file** (heredoc), not inline — inline `bash -c` with newlines/`&&` mis-parses over SSH:
```bash
$SSH_CMD "cat > /tmp/start_bench.sh << 'SCRIPT'
#!/bin/bash
docker run -d --name $CONTAINER_NAME --privileged --net=host --ipc=host --shm-size=128g \
  --device /dev/dri --device /dev/kfd --security-opt label=disable \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -v /opt/dcm/models:/models -v /opt/hyhal:/opt/hyhal:ro -v /var/log:/var/log \
  $VLLM_IMAGE bash -c 'export LD_LIBRARY_PATH=/opt/dtk/.hyhal/rocm_smi/lib:\$LD_LIBRARY_PATH && ldconfig && vllm serve $MODEL_PATH --served-model-name $MODEL_SERVED_NAME --trust-remote-code --tensor-parallel-size $TP_SIZE --dtype auto --max-num-seqs 32 --max-num-batched-tokens 65536 --max-model-len $MAX_MODEL_LEN --gpu-memory-utilization 0.92 --enable-prefix-caching --host 0.0.0.0 --port 8000'
SCRIPT
bash /tmp/start_bench.sh"
```
Note startup log line `Maximum concurrency for N tokens per request: X.XXx` and `GPU KV cache size: M tokens` — these define the **concurrency ceiling** (see Gotchas).

Poll until ready (models take 2-5 min to load):
```bash
until $SSH_CMD "docker logs $CONTAINER_NAME 2>&1 | grep -q 'startup complete'"; do
  sleep 15; echo "loading..."
done
```

Render `Case01-01_vllm-serve.png` from the docker run command + startup log tail.

---

## Phase 3 — Functional Verification

```bash
# Model list
$SSH_CMD "curl -s localhost:8000/v1/models"

# Chinese chat (validates TP output coherence)
$SSH_CMD "curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{\"model\":\"$MODEL_SERVED_NAME\",
       \"messages\":[{\"role\":\"user\",\"content\":\"用一句话解释张量并行\"}],
       \"max_tokens\":80}'"
```

Render `Case01-02_verify.png`.

---

## Phase 4 — Dataset Choice

Two supported load types:

**(A) `random` (RECOMMENDED for controlled studies)** — built into `vllm bench serve`, no download. Fixes input/output length exactly, isolates one variable at a time. Flags: `--dataset-name random --random-input-len N --random-output-len M --random-range-ratio 0.0 --ignore-eos`. `--ignore-eos` forces exactly M output tokens (clean decode measurement).
- **Prefix-cache caveat**: random's default fixed seed → identical prompts across runs of the same length → with `--enable-prefix-caching` ON, re-runs hit the KV cache and **TTFT collapses** (measures cache hit, not prefill). Two fixes: (preferred) give each sweep block a distinct `--seed` + `--random-range-ratio 1.0` so prompts are unique → Median TTFT is a valid cold number (see Phase 5 Study 1); (fallback) if you can't, use **P99 TTFT** as the cold-prefill proxy. Either way, lead multi-concurrency analysis with **output tok/s** (real decode work, cache-immune).

**(B) `sharegpt` (real-world mixed load)** — download once (hf-mirror for CN):
```bash
$SSH_CMD "docker exec $CONTAINER_NAME bash -c \
  'HF_ENDPOINT=https://hf-mirror.com python3 -c \
  \"from huggingface_hub import hf_hub_download; hf_hub_download(repo_id=\\\"anon8231489123/ShareGPT_Vicuna_unfiltered\\\", filename=\\\"ShareGPT_V3_unfiltered_cleaned_split.json\\\", local_dir=\\\"/opt/dcm\\\")\"'"
```
94145 conversations, ~641MB. Mean prompt ≈ 226 tok, completion ≈ 191 tok. Flags: `--dataset-name sharegpt --dataset-path <file>`.

---

## Phase 5 — Benchmark

Two complementary studies (run whichever the task asks; both is the full picture).

**Warmup (discard)** — run ONE throwaway block first; the first bench after startup pays
graph-replay + allocator warmup and skews block-1 numbers. Don't record it:
```bash
docker exec $CONTAINER_NAME vllm bench serve --host localhost --port 8000 --backend vllm \
  --model $MODEL_PATH --served-model-name $MODEL_SERVED_NAME --tokenizer $MODEL_PATH \
  --dataset-name random --random-input-len 1024 --random-output-len 128 \
  --num-prompts 2 --max-concurrency 1 --ignore-eos   # WARMUP — discard output
```

**Peak hardware sample** — kick a long bench block, and WHILE it runs grab `hy-smi` for the
under-load reading (pair with the Phase-1 idle baseline):
```bash
$SSH_CMD "docker exec $CONTAINER_NAME hy-smi"   # run mid-bench → ENV-01 peak panel
```

**Study 1 — Input-length sweep (single concurrency)**: isolates prefill cost vs TTFT, and proves decode (TPOT) is context-independent.
**Clean cold-TTFT**: `random` reuses a fixed seed → repeated lengths hit the prefix cache and TTFT collapses. To measure a TRUE cold TTFT at every length, either give each block a distinct `--seed` OR disable prefix caching for this sweep. Preferred — per-length seed:
```bash
SEED=1000
for IN in 1024 2048 4096 8192 16384 32768 65536; do
  echo "########## INPUT=$IN OUTPUT=$OUTPUT_LEN CONC=1 ##########"
  docker exec -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 $CONTAINER_NAME \
    vllm bench serve --host localhost --port 8000 --backend vllm \
    --model $MODEL_PATH --served-model-name $MODEL_SERVED_NAME --tokenizer $MODEL_PATH \
    --dataset-name random --random-input-len $IN --random-output-len $OUTPUT_LEN \
    --random-range-ratio 1.0 --seed $SEED \
    --num-prompts 4 --max-concurrency 1 --ignore-eos
  SEED=$((SEED+1))
done
```
(`--random-range-ratio 1.0` + per-block `--seed` makes prompts distinct → no cross-block cache reuse → Median TTFT is now a valid cold-prefill number, not just P99.)
Expected pattern: **TPOT flat** (~constant ms, bandwidth-bound decode), **TTFT rises super-linearly** with input (prefill compute + long-seq attention).

**Study 2 — Concurrency matrix (fixed input lengths)**: measures batching throughput scaling.
```bash
for IN in 2048 8192 32768; do
  for C in 1 4 8; do
    NP=$(( C * 4 ))
    echo "########## INPUT=$IN OUTPUT=512 CONC=$C ##########"
    docker exec -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 $CONTAINER_NAME \
      vllm bench serve --host localhost --port 8000 --backend vllm \
      --model $MODEL_PATH --served-model-name $MODEL_SERVED_NAME --tokenizer $MODEL_PATH \
      --dataset-name random --random-input-len $IN --random-output-len 512 \
      --random-range-ratio 0.0 --num-prompts $NP --max-concurrency $C --ignore-eos
  done
done
```
Lead with **output tok/s** scaling. Watch for the **KV cache ceiling**: max feasible concurrency ≈ `GPU_KV_cache_tokens / (input_len + output_len)`. Over-subscribing (e.g. 32K×8 = 262K > 228K cache) preempts heavily, fails requests, or terminates the engine — record this as a capacity-boundary finding, then `docker start` to recover.

Run these as **remote background scripts** (heredoc + `nohup`), poll with an `until grep -q ALL_DONE` loop — each block ≈ 4×(TTFT + 512×TPOT) ≈ 225s, full sweep is 30-40 min.

---

## Phase 6 — Compute Derived Metrics

For concurrency study, scaling efficiency:
```python
efficiency = (out_tps[c] / out_tps[1]) / c   # 1.0 = perfect linear
input_tok_s = total_tok_s - output_tok_s     # for sharegpt mixed-length runs
```
Flag any run where `Successful requests` < `num-prompts` (KV pressure / preemption) — mark partial in the report, don't average it in silently.

---

## Phase 7 — Render Screenshots (PIL)

Use `render_shots.py` pattern:

```python
from PIL import Image, ImageDraw, ImageFont

MONO = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 22)
CJK  = ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", 22)
BG = (30,30,30); BAR = (52,52,54); FG = (210,210,210)
GREEN=(126,211,33); CYAN=(86,194,214); YEL=(229,192,123); PROMPT=(97,175,239)

def is_cjk(ch):
    o = ord(ch)
    return 0x4E00<=o<=0x9FFF or 0x3000<=o<=0x30FF or 0xFF00<=o<=0xFFEF

def draw_line(d, x, y, text, color, mono, cjk):
    for ch in text:
        f = cjk if is_cjk(ch) else mono
        d.text((x, y), ch, font=f, fill=color)
        x += d.textlength(ch, font=f)
```

Title bar: macOS traffic-light buttons at x=16/42/68, y=16-30.
Title text centered with per-char CJK detection.

`ENV-01_hy-smi.png` — render the **idle baseline and the peak-under-load** captures as two
stacked panels in one image, and add a delta line (e.g. `功耗 70W→195W  VRAM 12%→98%  温度
38→72°C`) so the report shows the cards actually engaged.

Perf table (`Case01-05_perf-table.png`): PIL table, **neutral dark-gray header `(64,64,64)` white text** (NOT 海光红), light-gray zebra rows `(245,245,245)`, peak/highlight row light gray `(232,232,232)` with values in **bold black** (no red). Tables stay monochrome/neutral.

Scaling chart (`Case01-06_scaling-chart.png`): matplotlib dual-axis — charts MAY still use 海光红 `#B01F24` for the primary series (the no-red rule is **tables only**) + a contrasting color for secondary lines. Add `Hiragino Sans GB.ttc` to matplotlib font manager for CJK axis labels.

---

## Phase 8 — Build data.json + Generate Report

Follow Type B schema (`~/.claude/skills/test-report/SKILL.md`).

Key data.json fields:
```json
{
  "report_type": "B",
  "meta": {
    "hardware_platform": "海光 <CARD_TYPE> ×<TP_SIZE>（<SERVER_MODEL>）",
    "test_date": "<YYYY年MM月DD日>",
    "test_unit": "海光信息技术支持与优化中心"
  },
  "environment": {
    "hardware": {
      "server": "<from /sys/class/dmi/id/product_name>",
      "cpu": "<from lscpu Model name + sockets×cores×threads>",
      "gpu": "海光 <CARD_TYPE> ×<TP_SIZE>（单卡 <VRAM>GB 显存，功耗墙 <W>W）",
      "interconnect": "<XGMI 直连 | PCIe Gen5 ×16 经 switch — from rocm-smi --showtopotype + lspci LnkSta>"
    },
    "screenshots": [/* 5 ENV PNGs: hy-smi, lsblk, ip, lscpu, dcu-model */]
  },
  "test_cases": [{
    "steps": [/* 6 steps, each with screenshot */],
    "expected": [/* 5 expected results */],
    "result": "PASS"
  }],
  "analysis": "...均值 prompt X tok / completion Y tok（ShareGPT 分布）..."
}
```

Generate DOCX:
```bash
~/.claude/office-skills/venv/bin/python \
  ~/.claude/skills/test-report/generate.py \
  --data data.json \
  --output "海光<CARD_TYPE>x<TP_SIZE>_<MODEL_DISPLAY>_推理性能测试报告.docx"
```

---

## Phase 9 — Restore Original Container

The bench displaced whatever served the GPU before. After the report is done, ask the
user whether to restore it (it may have been a live demo on :8000/:8787).

```bash
# If the original was only stopped (not removed): one command
$SSH_CMD "docker stop $CONTAINER_NAME && docker rm $CONTAINER_NAME && docker start <existing_name>"
```
If the original was `rm`-ed, rebuild from the Phase-2 saved spec (`original_container.spec`
— IMAGE + CMD + BINDS + DEVICES) via a heredoc `docker run`. Confirm it's back with
`curl -s localhost:8000/v1/models` and (if applicable) the web UI port.

Leave the tuned bench instance running only if the user wants it; otherwise restore.

---

## Standard Report Tables

**Study 1 — input-length sweep (conc=1):**

| 输入长度 tokens | TTFT中位 ms | TTFT P99 ms(冷) | TPOT均值 ms | 输出吞吐 tok/s | 总吞吐 tok/s |
|---|---|---|---|---|---|

Longest-input row highlighted in light gray; values bold black (no red). Chart: TTFT (median + P99) vs input length on left axis, flat TPOT reference on right axis.

**Study 2 — concurrency matrix:**

| 输入长度 | 并发 | 输出吞吐 tok/s | 总吞吐 tok/s | TPOT均值 ms | 成功请求 |
|---|---|---|---|---|---|

Banded by input length (gray shades); output tok/s **bold black** (no red); infeasible cells grayed "超容量"; partial-success in orange. Chart: output tok/s vs concurrency, one line per input length, dashed ideal-linear reference, annotate KV-cache ceiling.

**Sharegpt single-axis (legacy, mixed-length):**

| 并发 | 输出吞吐 tok/s | 输入吞吐 tok/s | 总吞吐 tok/s | 请求率 req/s | TTFT中位 ms | TPOT均值 ms | P99 TPOT ms |
|------|--------------|--------------|------------|------------|-----------|-----------|-----------|

---

## Critical Gotchas

| Issue | Symptom | Fix |
|-------|---------|-----|
| `max-num-seqs` too small (e.g., 2) | Throughput cap regardless of concurrency, TTFT explosion at c>2 | Always use 256+ |
| `max-num-batched-tokens` too small (e.g., 2048) | Same symptom, batching bottleneck | Always use 8192+ |
| `gpu-memory-utilization 0.8` hardcoded | Wastes VRAM, lower actual throughput | Use 0.92 for bench |
| bench 400 Bad Request | Using `--backend openai-chat` for completions | Use `--backend openai --endpoint /v1/completions` |
| HF tokenizer download timeout | Air-gapped server; served-model-name ≠ HF repo | Add `--tokenizer /local/model/path` + `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` |
| CJK squares in PIL screenshots | PingFang.ttc not PIL-loadable | Use `Hiragino Sans GB.ttc` |
| `--enforce-eager` slows decode | No hipgraph, lower decode throughput | Drop flag → hipgraph captures ~85 shapes |
| SSH Permission denied (intermittent) | Too many concurrent sessions | `-o ConnectTimeout=10`, retry once |
| **"no ROCm-capable device is detected"** crash | Missing 海光 HAL libs in container | Mount `-v /opt/hyhal:/opt/hyhal:ro` + `--security-opt label=disable` + `LD_LIBRARY_PATH=/opt/dtk/.hyhal/rocm_smi/lib`; copy mounts from a known-good container via `docker inspect` |
| **Wrong card model in report** (hardcoded `CARD_TYPE`) | Report says e.g. BW100 but cards are BW150 | **Auto-detect** `CARD_TYPE` from `rocm-smi --showproductname` (Card Series) in Phase 1 — never hardcode. Host-side `rocm-smi` returns empty → must `docker exec` into a DTK container. Always ship the `ENV-05_dcu-model.png` proof screenshot. |
| `max_model_len > max_position_embeddings` ValueError | Requested context exceeds the model's native context window (e.g. 32768) | Set `-e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` (RoPE extrapolates; output quality degrades past native but **perf metrics stay valid** — latency/throughput are shape/FLOP-bound) |
| Inline `bash -c` over SSH mis-parses | Newlines/`&&`/`\` break command | Write launch + bench as remote heredoc script file, then `bash /tmp/x.sh` |
| TTFT collapses on re-run / mean << median | `random` fixed-seed prompts + prefix-caching → cache hit | Use **P99 TTFT** (cold) for prefill cost; lead throughput analysis with **output tok/s** |
| Engine exits / requests fail at high conc + long input | KV cache over-subscribed (`conc × (in+out) > KV_cache_tokens`) | Compute ceiling from startup log; treat as capacity finding; `docker start` to recover |
| `Successful requests` < `num-prompts` | Preemption under KV pressure | Mark run partial in report; don't silently average |

---

## Standard Test Matrices

**Input-length sweep (conc=1, output fixed 512):** `1K / 2K / 4K / 8K / 16K / 32K / 64K`
**Concurrency matrix (output fixed 512):** input `2K / 8K / 32K` × concurrency `1 / 4 / 8`

Cap concurrency at the KV-cache ceiling for the longest input. For short-input throughput-saturation studies (sharegpt), a wider ladder `1 / 8 / 32 / 64 / 128` works — reduce max if `max-num-seqs` or VRAM limits.

---

## Report Naming Convention

```
海光<CARD_TYPE>x<N>_<MODEL_DISPLAY>_推理性能测试报告.docx
```

Example: `海光BW150x4_Large-LLM_推理性能测试报告.docx` (CARD_TYPE auto-detected in Phase 1, e.g. BW150 — never hardcoded)

---

## Multi-Model Mode

To benchmark several models into ONE report (e.g. Model-A vs Model-B vs Model-C on the
same cards), loop Phases 1.5–6 per model. Only one model can hold the
cards at a time → run **sequentially**.

```
for each MODEL in MODELS:
  Phase 1.5  preflight (per-model config.json → its own max-model-len + safe matrix)
  Phase 2    launch CONTAINER_NAME=bench-<served_name> (stop previous model's container first)
  Phase 3    functional verify
  Phase 5    warmup-discard → studies on that model's ✓ combos → screenshots tagged <served_name>
  Phase 6    derived metrics → append to results[<display>]
  Phase 2'   docker stop bench-<served_name>   # free cards for next model
```

Per-model artifacts: prefix screenshot/table filenames with the served name
(`modela_Case01-05...`, `modelb_Case01-05...`) so they don't collide.

**Report shape (multi-model):** one Case group per model (Case01/Case02 per model, or a
`<Model> — 输入扫描` / `<Model> — 并发矩阵` naming), PLUS a **cross-model comparison table**
as the lead result:

| 模型 | 参数量 | 权重(GB) | 单流输出tok/s | 峰值输出tok/s@并发 | TPOT均值ms | 最大上下文 |
|---|---|---|---|---|---|---|

Neutral table colors (no 海光红) — dark-gray header, best value per column **bold black**.
Note differing native context / KV budget per model (preflight prints each). Keep the test
环境 (hardware/software) section shared; only the model dependency row changes per model.

Caveat: cross-model numbers are comparable ONLY if input/output lengths + concurrency ladder
are identical across models. Fix the same test matrix for all, and cap it at the SMALLEST
model's KV budget so every model runs the same ✓ combos.

---

## Pipeline Checklist

0. Collect params (Step 0) — don't hand-pick MAX_MODEL_LEN/native ctx; preflight derives them.
1. Env discovery + **idle hy-smi baseline** + **auto-detect CARD_TYPE** (`rocm-smi --showproductname`) + lscpu + interconnect (Phase 1). NEVER hardcode the card model.
1.5. **Preflight**: pre-launch estimate → set max-model-len + VLLM_ALLOW_LONG; ground-truth gate after launch → OOM-safe ✓ matrix (Phase 1.5).
2. Save displaced container spec, launch tuned bench instance (Phase 2).
3. Functional verify (Phase 3).
4. Dataset choice (Phase 4).
5. **Warmup-discard** → studies on ✓ combos only → **peak hy-smi** mid-bench → clean cold-TTFT via per-block `--seed` (Phase 5).
6. Derived metrics; flag partial runs (Phase 6).
7. Screenshots incl. **idle+peak ENV-01 dual panel** (Phase 7).
8. data.json + DOCX (Phase 8).
9. **Restore original container** (Phase 9).

## Backlog

All identified gaps integrated (preflight OOM-gate, auto max-model-len, idle/peak hy-smi,
clean cold-TTFT, warmup-discard, Phase 9 restore, multi-model mode). Add new items here as
they surface in real runs.

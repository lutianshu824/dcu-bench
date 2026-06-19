#!/usr/bin/env python3
"""
DCU bench preflight — compute KV-cache token budget and an OOM-safe test matrix
BEFORE launching any benchmark. Deterministic; no model-in-the-loop.

Two ways to get the KV token budget:
  (A) --kv-tokens N         use vLLM's startup-log value verbatim (GROUND TRUTH,
                            preferred — copy "GPU KV cache size: N tokens").
  (B) compute from model config + hardware (for PRE-launch planning, before the
      container is even started). Pass --config /path/to/config.json (or the
      individual --layers/--kv-heads/--head-dim) plus --vram-gb/--tp/--gpu-util.

Output: per-card weight footprint, KV token budget, and a feasibility matrix of
(input_len × concurrency) marking which combos fit (with a safety margin).

Usage examples:
  # Ground-truth budget from startup log:
  preflight.py --kv-tokens 228864 --output-len 512

  # Pre-launch estimate for a large BF16 model on 4×64GB cards:
  preflight.py --config /models/large-llm/config.json --weights-gb 136 \
               --vram-gb 64 --tp 4 --gpu-util 0.92 --output-len 512
"""
import argparse, json, math, sys

def kv_bytes_per_token(layers, kv_heads, head_dim, dtype_bytes):
    # K and V, all layers, all KV heads, full head_dim, summed across the whole
    # model (vLLM splits this across TP cards, but the token *budget* it reports
    # is already the aggregate, so we keep it aggregate too).
    return 2 * layers * kv_heads * head_dim * dtype_bytes

def from_config(path):
    cfg = json.load(open(path))
    layers = cfg["num_hidden_layers"]
    kv_heads = cfg.get("num_key_value_heads", cfg["num_attention_heads"])
    head_dim = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    return layers, kv_heads, head_dim, cfg.get("max_position_embeddings")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv-tokens", type=int, help="KV budget from vLLM startup log (ground truth)")
    ap.add_argument("--config", help="path to model config.json (for pre-launch estimate)")
    ap.add_argument("--layers", type=int); ap.add_argument("--kv-heads", type=int)
    ap.add_argument("--head-dim", type=int)
    ap.add_argument("--dtype-bytes", type=int, default=2, help="bf16/fp16=2, fp8=1")
    ap.add_argument("--weights-gb", type=float, help="model weight footprint GB (e.g. 136)")
    ap.add_argument("--vram-gb", type=float, help="per-card VRAM GB")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--gpu-util", type=float, default=0.92)
    ap.add_argument("--output-len", type=int, default=512)
    ap.add_argument("--safety", type=float, default=0.9, help="usable fraction of KV budget")
    ap.add_argument("--inputs", default="1024,2048,4096,8192,16384,32768,65536")
    ap.add_argument("--concs", default="1,4,8,16,32")
    args = ap.parse_args()

    native_ctx = None
    if args.kv_tokens:
        kv_tokens = args.kv_tokens
        src = "vLLM startup log (ground truth)"
    else:
        if args.config:
            layers, kv_heads, head_dim, native_ctx = from_config(args.config)
        elif args.layers and args.kv_heads and args.head_dim:
            layers, kv_heads, head_dim = args.layers, args.kv_heads, args.head_dim
        else:
            sys.exit("need --kv-tokens OR --config OR (--layers --kv-heads --head-dim)")
        if not (args.weights_gb and args.vram_gb):
            sys.exit("computed budget needs --weights-gb and --vram-gb")
        bpt = kv_bytes_per_token(layers, kv_heads, head_dim, args.dtype_bytes)
        total_vram = args.vram_gb * args.tp * 1e9
        kv_bytes = total_vram * args.gpu_util - args.weights_gb * 1e9
        if kv_bytes <= 0:
            sys.exit(f"weights {args.weights_gb}GB exceed usable VRAM "
                     f"{total_vram*args.gpu_util/1e9:.0f}GB at gpu-util {args.gpu_util} — raise TP")
        kv_tokens = int(kv_bytes / bpt)
        src = (f"computed: layers={layers} kv_heads={kv_heads} head_dim={head_dim} "
               f"→ {bpt/1024:.0f}KB/token, weights {args.weights_gb}GB")

    usable = int(kv_tokens * args.safety)
    inputs = [int(x) for x in args.inputs.split(",")]
    concs  = [int(x) for x in args.concs.split(",")]
    out = args.output_len

    print(f"KV token budget : {kv_tokens:,}  ({src})")
    if not args.kv_tokens:
        print("  ! computed budget OVERESTIMATES by ~25-35% (ignores activation/CUDA-graph/")
        print("    fragmentation overhead, ~5-7GB/card). Treat as upper bound; re-confirm")
        print("    with vLLM startup 'GPU KV cache size' and re-run with --kv-tokens.")
        print("    For planning, prefer --safety 0.6 on the computed path.")
    print(f"Usable (×{args.safety}) : {usable:,} tokens")
    print(f"Output length   : {out}")
    if native_ctx:
        print(f"Model native ctx: {native_ctx}  "
              f"(inputs beyond this need VLLM_ALLOW_LONG_MAX_MODEL_LEN=1)")
    longest = max(inputs) + out
    print(f"Suggested --max-model-len: {longest}  (longest input {max(inputs)} + output {out})")
    print()

    # Per-input max safe concurrency
    print("Max safe concurrency per input length (floor(usable/(in+out))):")
    for n in inputs:
        c = max(0, usable // (n + out))
        flag = "" if c >= 1 else "  <-- single request already exceeds budget!"
        print(f"  input {n:>6} : conc <= {c}{flag}")
    print()

    # Feasibility matrix
    print(f"Feasibility matrix (✓ fits / ✗ over budget), rows=input, cols=conc {concs}:")
    header = "  input \\ conc | " + " ".join(f"{c:>4}" for c in concs)
    print(header); print("  " + "-"*(len(header)-2))
    for n in inputs:
        cells = []
        for c in concs:
            need = c * (n + out)
            cells.append(" ✓  " if need <= usable else " ✗  ")
        print(f"  {n:>11} | " + " ".join(cells))
    print()
    print("Run only ✓ combos. Drop ✗ combos or mark them '超容量' in the report.")

if __name__ == "__main__":
    main()

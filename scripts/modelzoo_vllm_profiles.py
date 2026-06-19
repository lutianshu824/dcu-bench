#!/usr/bin/env python3
"""Build dcu-bench profiles from Hygon ModelZoo vLLM repositories.

The script is intentionally conservative: it inventories ModelZoo repos that use
the vLLM backend and classifies the benchmark workload, but it does not assume a
local weight path is runnable until the operator confirms it.
"""
import argparse
import datetime as _dt
import json
import pathlib
import re
import sys
import urllib.request


DEFAULT_SNAPSHOT_CANDIDATES = [
    pathlib.Path.home() / ".claude/skills/dcu-modelzoo/data/modelzoo_snapshot.json",
    pathlib.Path.home() / ".codex/skills/dcu-modelzoo/data/modelzoo_snapshot.json",
    pathlib.Path.home() / ".cc-switch/skills/dcu-modelzoo/data/modelzoo_snapshot.json",
]
LIVE_API = (
    "https://developer.sourcefind.cn/codes/api/v4/groups/modelzoo/projects"
    "?per_page=100&include_subgroups=true&order_by=name&sort=asc&page="
)


TASK_RULES = [
    ("embedding", ["embedding", "embeddings", "bge-m3", "jina-embedding"]),
    ("rerank-or-reward", ["rerank", "reward", "-rm", "_rm", " her-rm", "guard"]),
    ("ocr", ["ocr", "mineru", "menu-ocr"]),
    ("speech-or-tts", ["speech", "tts", "voice", "audio", "asr"]),
    ("multimodal-chat", ["llava", "-vl", "_vl", "glm-4v", "glm-4.6v", "vision", "multimodal", "qwen3-omni"]),
]

FAMILY_RULES = [
    ("qwen", ["qwen"]),
    ("deepseek", ["deepseek"]),
    ("llama", ["llama", "codellama"]),
    ("glm", ["chatglm", "glm"]),
    ("kimi", ["kimi", "moonshot"]),
    ("minimax", ["minimax"]),
    ("internlm", ["internlm", "intern-s"]),
    ("mistral", ["mistral", "mixtral"]),
    ("gemma", ["gemma"]),
    ("baichuan", ["baichuan"]),
    ("hunyuan", ["hunyuan"]),
    ("ernie", ["ernie"]),
    ("falcon", ["falcon"]),
    ("phi", ["phi"]),
    ("granite", ["granite"]),
]


def norm_name(value):
    value = re.sub(r"(?i)([_-]?vllm)$", "", value)
    value = re.sub(r"[^A-Za-z0-9]+", "-", value).strip("-").lower()
    return value or "model"


def display_name(value):
    return re.sub(r"(?i)([_-]?vllm)$", "", value).strip("_-")


def contains_any(text, needles):
    low = text.lower()
    return any(n in low for n in needles)


def classify_task(row):
    text = f"{row.get('name', '')} {row.get('path', '')} {row.get('desc', '')}".lower()
    text = re.sub(r"[_-]?vllm\b", " ", text)
    for task, needles in TASK_RULES:
        if contains_any(text, needles):
            return task
    return "text-generation"


def classify_family(row):
    text = f"{row.get('name', '')} {row.get('path', '')} {row.get('desc', '')}".lower()
    for family, needles in FAMILY_RULES:
        if contains_any(text, needles):
            return family
    return "unknown"


def estimate_params_b(name):
    # Match common forms: 7B, 72b, A13B, 1.7-mini, but avoid dates like 4.0.
    matches = re.findall(r"(?<![A-Za-z0-9])(?:[A-Za-z])?(\d+(?:\.\d+)?)\s*[Bb](?![A-Za-z])", name)
    if not matches:
        return None
    return float(matches[-1])


def load_snapshot(path):
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise SystemExit(f"snapshot must be a JSON list: {path}")
    return rows


def load_live():
    rows = []
    for page in range(1, 20):
        url = LIVE_API + str(page)
        req = urllib.request.Request(url, headers={"User-Agent": "dcu-bench-modelzoo/1"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.load(resp)
        if not data:
            break
        for r in data:
            rows.append(
                {
                    "id": r["id"],
                    "name": r["name"],
                    "path": r["path"],
                    "url": r["web_url"],
                    "desc": (r.get("description") or "").replace("\n", " ").strip(),
                    "updated": r["last_activity_at"][:10],
                    "clone": f"https://developer.sourcefind.cn/codes/{r['path_with_namespace']}.git",
                }
            )
        if len(data) < 100:
            break
    return sorted(rows, key=lambda x: x["name"].lower())


def default_snapshot():
    for path in DEFAULT_SNAPSHOT_CANDIDATES:
        if path.exists():
            return path
    return None


def is_vllm_repo(row):
    name = row.get("name", "").lower()
    path = row.get("path", "").lower()
    return name.endswith("_vllm") or name.endswith("-vllm") or path.endswith("_vllm") or path.endswith("-vllm")


def status_for_task(task):
    if task == "text-generation":
        return "ready_for_text_bench", "Use the existing random/sharegpt text-generation benchmark."
    if task == "multimodal-chat":
        return "needs_multimodal_workload", "vLLM backend exists, but the current dcu-bench workload is text-only."
    return "unsupported_by_text_bench", f"Detected {task}; add a dedicated workload before benchmarking."


def build_profile(row, model_root):
    task = classify_task(row)
    status, reason = status_for_task(task)
    served = norm_name(row.get("name") or row.get("path") or "model")
    params_b = estimate_params_b(row.get("name", ""))
    return {
        "repo_name": row.get("name"),
        "repo_path": row.get("path"),
        "repo_url": row.get("url"),
        "clone_url": row.get("clone"),
        "updated": row.get("updated"),
        "backend": "vllm",
        "task": task,
        "status": status,
        "status_reason": reason,
        "family": classify_family(row),
        "model_display": display_name(row.get("name") or row.get("path") or "model"),
        "model_served_name": served,
        "model_path": f"{model_root.rstrip('/')}/{served}",
        "model_path_confirmed": False,
        "params_b": params_b,
        "weights_gb": None,
        "tp_size": None,
        "extra_vllm_args": [],
        "verify_prompt": "用一句话解释张量并行",
        "notes": "Confirm local weight path, weights_gb, tp_size, and any trust_remote_code/model-specific args before running.",
    }


def render_markdown(payload):
    rows = payload["models"]
    lines = [
        f"# ModelZoo vLLM Profiles ({payload['generated_at']})",
        "",
        f"- Source: {payload['source']}",
        f"- vLLM repos: {payload['counts']['vllm_repos']}",
        f"- text-generation ready candidates: {payload['counts']['ready_for_text_bench']}",
        "",
        "| Repo | Task | Status | Family | Updated |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| [{r['repo_name']}]({r['repo_url']}) | {r['task']} | {r['status']} | "
            f"{r['family']} | {r.get('updated') or ''} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Generate dcu-bench profiles for ModelZoo vLLM repos.")
    ap.add_argument("--backend", default="vllm", choices=["vllm"], help="only vllm is implemented")
    ap.add_argument("--snapshot", help="path to modelzoo_snapshot.json; defaults to installed dcu-modelzoo snapshot")
    ap.add_argument("--live", action="store_true", help="fetch live ModelZoo project list instead of reading snapshot")
    ap.add_argument("--model-root", default="/models", help="in-container root used for model_path guesses")
    ap.add_argument("--task", default="all", help="filter by task, e.g. text-generation or all")
    ap.add_argument("--out", help="write JSON profile payload to this path")
    ap.add_argument("--markdown", help="also write a Markdown inventory table")
    args = ap.parse_args()

    if args.live:
        rows = load_live()
        source = "LIVE GitLab API"
    else:
        snap = pathlib.Path(args.snapshot) if args.snapshot else default_snapshot()
        if not snap:
            searched = ", ".join(str(p) for p in DEFAULT_SNAPSHOT_CANDIDATES)
            raise SystemExit(f"no snapshot found; pass --snapshot. searched: {searched}")
        rows = load_snapshot(snap)
        source = str(snap)

    vllm_rows = [r for r in rows if is_vllm_repo(r)]
    profiles = [build_profile(r, args.model_root) for r in vllm_rows]
    if args.task != "all":
        profiles = [p for p in profiles if p["task"] == args.task]

    counts = {
        "source_repos": len(rows),
        "vllm_repos": len(vllm_rows),
        "selected": len(profiles),
        "ready_for_text_bench": sum(1 for p in profiles if p["status"] == "ready_for_text_bench"),
        "needs_multimodal_workload": sum(1 for p in profiles if p["status"] == "needs_multimodal_workload"),
        "unsupported_by_text_bench": sum(1 for p in profiles if p["status"] == "unsupported_by_text_bench"),
    }
    payload = {
        "schema_version": 1,
        "generated_at": _dt.date.today().isoformat(),
        "source": source,
        "backend": args.backend,
        "counts": counts,
        "models": profiles,
    }

    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        md = pathlib.Path(args.markdown)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(render_markdown(payload), encoding="utf-8")

    print(json.dumps(counts, ensure_ascii=False, indent=2))
    if not args.out:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)

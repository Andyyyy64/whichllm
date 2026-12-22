#!/usr/bin/env python3
"""Rank uncensored models for this machine, then measure each one's real speed.

Steps:
  1. ``whichllm --uncensored --json`` picks the uncensored / abliterated models
     that fit this hardware (skipped when --models is given).
  2. ``whichllm bench <model>`` downloads each one, runs it on a local runtime
     (llama-server, Ollama or LM Studio) and records tok/s.
  3. A table (estimate vs measured) is printed and written to JSON and CSV.

Examples:
  python scripts/bench_uncensored.py --dry-run             # show the plan only
  python scripts/bench_uncensored.py --top 3 --yes         # download + measure
  python scripts/bench_uncensored.py --max-size-gb 6 --top 5 --yes
  python scripts/bench_uncensored.py --models huihui-ai/Qwen3-8B-abliterated --yes

This measures speed and memory, not answer quality or refusal rate. Run it on
the machine you care about: the numbers are for that machine only.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

_GB = 10**9


def whichllm(*args: str, capture: bool = False) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "whichllm", *args]
    return subprocess.run(cmd, text=True, capture_output=capture)


def extract_json(text: str) -> dict:
    """The JSON object in ``text``; progress lines may surround it."""
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "models" in value:
            return value
    raise ValueError("no ranking JSON in whichllm output")


def rank_uncensored(args: argparse.Namespace) -> list[dict]:
    cmd = ["--uncensored", "--json", "--top", str(args.top)]
    cmd += ["--context-length", str(args.context_length), "--profile", args.profile]
    if args.cpu_only:
        cmd.append("--cpu-only")
    if args.quant:
        cmd += ["--quant", args.quant]
    if args.refresh:
        cmd.append("--refresh")
    result = whichllm(*cmd, capture=True)
    if result.returncode != 0:
        sys.exit(f"ranking failed:\n{result.stdout}\n{result.stderr}")
    rows = extract_json(result.stdout)["models"]
    rows = [r for r in rows if r.get("can_run", True)]
    if args.max_size_gb:
        rows = [
            r for r in rows if (r.get("file_size_bytes") or 0) <= args.max_size_gb * _GB
        ]
    return rows


def explicit_rows(models: list[str], quant: str | None) -> list[dict]:
    return [
        {"model_id": m, "quant_type": quant, "estimated_tok_per_sec": None}
        for m in models
    ]


def saved_reports() -> set[Path]:
    from whichllm.bench.report import reports_dir

    folder = reports_dir()
    return set(folder.glob("*.json")) if folder.is_dir() else set()


def bench_one(row: dict, args: argparse.Namespace) -> dict:
    """Run ``whichllm bench`` for one row and read back the report it saved."""
    cmd = [
        "bench",
        row["model_id"],
        "--runs",
        str(args.runs),
        "--tokens",
        str(args.tokens),
        "--context-length",
        str(args.context_length),
        "--backend",
        args.backend,
    ]
    if row.get("quant_type"):
        cmd += ["--quant", row["quant_type"]]
    if args.cpu_only:
        cmd.append("--cpu-only")
    if args.yes:
        cmd.append("--yes")
    if args.url:
        cmd += ["--url", args.url]
    if args.served_model:
        cmd += ["--model", args.served_model]

    before = saved_reports()
    proc = whichllm(*cmd)
    new = sorted(saved_reports() - before)
    out = {
        "model_id": row["model_id"],
        "quant": row.get("quant_type"),
        "file_size_gb": (
            round(row["file_size_bytes"] / _GB, 2)
            if row.get("file_size_bytes")
            else None
        ),
        "estimated_tok_per_sec": row.get("estimated_tok_per_sec"),
        "quality_score": row.get("quality_score"),
        "status": "ok" if proc.returncode == 0 and new else "failed",
        "measured_median_tok_per_sec": None,
        "measured_runs": None,
        "vram_used_mb": None,
        "report": None,
    }
    if out["status"] == "ok":
        report = json.loads(new[-1].read_text(encoding="utf-8"))
        measurement = report.get("measurement", {})
        out["measured_median_tok_per_sec"] = measurement.get("median_tok_per_sec")
        out["measured_runs"] = measurement.get("tok_per_sec")
        out["vram_used_mb"] = measurement.get("vram_used_mb")
        out["quant"] = report.get("model", {}).get("quant") or out["quant"]
        out["report"] = str(new[-1])
    return out


def fmt(value, spec: str = ".1f") -> str:
    return "-" if value is None else format(value, spec)


def print_table(results: list[dict]) -> None:
    head = f"{'#':>2}  {'model':<52} {'quant':<8} {'est':>7} {'real':>7} {'diff':>7} {'VRAM MB':>8}  status"
    print("\n" + head + "\n" + "-" * len(head))
    for i, r in enumerate(results, 1):
        est, real = r["estimated_tok_per_sec"], r["measured_median_tok_per_sec"]
        diff = f"{(real - est) / est * 100:+.0f}%" if est and real else "-"
        print(
            f"{i:>2}  {r['model_id'][:52]:<52} {str(r['quant'] or '-'):<8} "
            f"{fmt(est):>7} {fmt(real):>7} {diff:>7} {fmt(r['vram_used_mb'], '.0f'):>8}  "
            f"{r['status']}"
        )


def write_outputs(results: list[dict], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"uncensored_bench_{stamp}.json"
    csv_path = out_dir / f"uncensored_bench_{stamp}.csv"
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    columns = [
        "model_id",
        "quant",
        "file_size_gb",
        "quality_score",
        "estimated_tok_per_sec",
        "measured_median_tok_per_sec",
        "vram_used_mb",
        "status",
        "report",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    return json_path, csv_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--top", type=int, default=5, help="how many ranked models (5)")
    p.add_argument("--models", nargs="+", help="benchmark these repos, skip ranking")
    p.add_argument("--quant", help="force a quant such as Q4_K_M")
    p.add_argument("--max-size-gb", type=float, help="skip files larger than this")
    p.add_argument("--context-length", default="4096", help="e.g. 4096, 32k")
    p.add_argument("--profile", default="general", help="ranking profile (general)")
    p.add_argument("--runs", type=int, default=3, help="measured runs per model (3)")
    p.add_argument("--tokens", type=int, default=128, help="tokens per run (128)")
    p.add_argument(
        "--backend",
        default="auto",
        help="auto | llama-server | ollama | lm-studio | openai",
    )
    p.add_argument("--url", help="server URL for --backend openai")
    p.add_argument("--served-model", help="served model name for --backend openai")
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--refresh", action="store_true", help="ignore whichllm caches")
    p.add_argument(
        "--yes",
        action="store_true",
        help="download models without asking (they can be several GB each)",
    )
    p.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    p.add_argument("--output-dir", type=Path, default=Path("bench_results"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rows = (
        explicit_rows(args.models, args.quant) if args.models else rank_uncensored(args)
    )
    if not rows:
        print("No uncensored models fit this machine with those filters.")
        return 1

    print(f"Plan: {len(rows)} uncensored model(s)")
    for i, r in enumerate(rows, 1):
        size = r.get("file_size_bytes")
        print(
            f"  {i}. {r['model_id']}  {r.get('quant_type') or ''}  "
            f"{fmt(size / _GB if size else None, '.1f')} GB  "
            f"est {fmt(r.get('estimated_tok_per_sec'))} tok/s"
        )
    if args.dry_run:
        return 0

    results = []
    for i, row in enumerate(rows, 1):
        print(f"\n=== [{i}/{len(rows)}] {row['model_id']} ===")
        results.append(bench_one(row, args))

    print_table(results)
    json_path, csv_path = write_outputs(results, args.output_dir)
    print(f"\nSaved: {json_path}\n       {csv_path}")
    return 0 if any(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""``sigma-val`` command line."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

SANITY_PREMISE = (
    "The Supreme Court held that the city's review of the officer's text messages was a "
    "reasonable search, and it reversed the judgment of the Court of Appeals for the Ninth "
    "Circuit."
)
SANITY_CASES = [
    # (name, claim, expected NLI label, expected MiniCheck label)
    ("entailment", "The Supreme Court reversed the Ninth Circuit's judgment.", "entailment",
     "supported"),
    ("contradiction", "The Supreme Court affirmed the Ninth Circuit's judgment.",
     "contradiction", "unsupported"),
    ("neutral", "The officer was later promoted to the rank of lieutenant.", "neutral",
     "unsupported"),
]
_BENCH_PREMISE = (
    "Petitioner Ontario acquired alphanumeric pagers able to send and receive text messages. "
    "Its contract with its service provider provided for a monthly limit on the number of "
    "characters each pager could send or receive, and specified that usage exceeding that "
    "number would result in an additional fee. "
) * 6


def _gpu_info() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            device=torch.cuda.get_device_name(0),
            capability=".".join(map(str, torch.cuda.get_device_capability(0))),
            total_vram_gib=round(props.total_memory / 2**30, 2),
            bf16_supported=torch.cuda.is_bf16_supported(),
        )
    return info


def _peak_gib() -> float:
    import torch

    return round(torch.cuda.max_memory_allocated() / 2**30, 3)


def _verify_nli(batch_size: int, n_bench: int) -> dict[str, Any]:
    import torch

    from sigma_val.verifiers.nli import DEFAULT_NLI_MODEL, NLIVerifier

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    nli = NLIVerifier(DEFAULT_NLI_MODEL, batch_size=batch_size)
    load_s = time.perf_counter() - t0
    weights_gib = round(torch.cuda.memory_allocated() / 2**30, 3)
    rows = nli.classify_pairs([SANITY_PREMISE] * 3, [c[1] for c in SANITY_CASES])
    checks = []
    for (name, claim, expected, _), row in zip(SANITY_CASES, rows, strict=True):
        checks.append(
            {
                "case": name,
                "claim": claim,
                "expected": expected,
                "predicted": row["label"],
                "probabilities": {k: round(row[k], 4) for k in ("entailment", "neutral",
                                                               "contradiction")},
                "pass": row["label"] == expected,
            }
        )
    nli.benchmark([_BENCH_PREMISE] * 8, ["The city used pagers."] * 8)  # warm-up
    bench = nli.benchmark([_BENCH_PREMISE] * n_bench, ["The city used pagers."] * n_bench)
    out = {
        "model": DEFAULT_NLI_MODEL,
        "dtype": str(next(nli.model.parameters()).dtype),
        "device": str(next(nli.model.parameters()).device),
        "id2label": {str(k): v for k, v in nli.model.config.id2label.items()},
        "load_seconds": round(load_s, 2),
        "weights_vram_gib": weights_gib,
        "peak_vram_gib": _peak_gib(),
        "batch_size": batch_size,
        "bench_premise_tokens": len(nli.tokenizer(_BENCH_PREMISE)["input_ids"]),
        "throughput_pairs_per_s": round(bench["pairs_per_second"], 2),
        "sanity": checks,
        "pass": all(c["pass"] for c in checks),
    }
    nli.unload()
    out["vram_after_unload_gib"] = round(torch.cuda.memory_allocated() / 2**30, 3)
    return out


def _verify_minicheck(batch_size: int, n_bench: int) -> dict[str, Any]:
    import torch

    from sigma_val.verifiers.minicheck import DEFAULT_MINICHECK_MODEL, MiniCheckVerifier

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    mc = MiniCheckVerifier(DEFAULT_MINICHECK_MODEL, batch_size=batch_size)
    load_s = time.perf_counter() - t0
    weights_gib = round(torch.cuda.memory_allocated() / 2**30, 3)
    out: dict[str, Any] = {
        "model": DEFAULT_MINICHECK_MODEL,
        "dtype": str(next(mc.model.parameters()).dtype),
        "device": str(next(mc.model.parameters()).device),
        "load_seconds": round(load_s, 2),
        "weights_vram_gib": weights_gib,
        "batch_size": batch_size,
        "prompt_styles": {},
    }
    for style in ("official", "instruction"):
        mc.prompt_style = style
        from sigma_val.verifiers.minicheck import resolve_label_token_ids

        mc.label_token_ids = resolve_label_token_ids(mc.tokenizer, style)
        rows = mc.score_pairs([SANITY_PREMISE] * 3, [c[1] for c in SANITY_CASES])
        checks = [
            {
                "case": name,
                "claim": claim,
                "expected": expected,
                "predicted": row["label"],
                "p_supported": round(row["supported"], 4),
                "pass": row["label"] == expected,
            }
            for (name, claim, _, expected), row in zip(SANITY_CASES, rows, strict=True)
        ]
        out["prompt_styles"][style] = {
            "label_token_ids": mc.label_token_ids,
            "label_tokens": {
                k: mc.tokenizer.convert_ids_to_tokens(v) for k, v in mc.label_token_ids.items()
            },
            "sanity": checks,
            "pass": all(c["pass"] for c in checks),
        }
    mc.prompt_style = "official"
    mc.label_token_ids = resolve_label_token_ids(mc.tokenizer, "official")
    mc.score_pairs([_BENCH_PREMISE] * 8, ["The city used pagers."] * 8)  # warm-up
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    mc.score_pairs([_BENCH_PREMISE] * n_bench, ["The city used pagers."] * n_bench)
    torch.cuda.synchronize()
    out["throughput_pairs_per_s"] = round(n_bench / (time.perf_counter() - t0), 2)
    out["peak_vram_gib"] = _peak_gib()
    out["pass"] = out["prompt_styles"]["official"]["pass"]
    mc.unload()
    out["vram_after_unload_gib"] = round(torch.cuda.memory_allocated() / 2**30, 3)
    return out


def cmd_verify_gpu(args: argparse.Namespace) -> int:
    info = _gpu_info()
    report: dict[str, Any] = {"gpu": info}
    if not info["cuda_available"]:
        print(json.dumps(report, indent=2))
        print("FAIL: CUDA is not available (did you run `uv sync --extra cu130`?)",
              file=sys.stderr)
        return 1
    report["nli"] = _verify_nli(args.batch_size, args.n_bench)
    report["minicheck"] = _verify_minicheck(args.batch_size, args.n_bench)
    report["pass"] = bool(report["nli"]["pass"] and report["minicheck"]["pass"])
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if report["pass"] else 2


def cmd_audit_v01(args: argparse.Namespace) -> int:
    from sigma_val.audit_v01 import run_audit, write_audit

    raw_pdfs = Path(args.raw_pdfs) if args.raw_pdfs else Path(args.oyez)
    result = run_audit(Path(args.outputs), Path(args.oyez), Path(args.readme), raw_pdfs)
    path = write_audit(result, Path(args.out))
    nli = result["nli_label_inversion"]
    syl = result["syllabus_leakage"]
    quon = result["quon_arch_wireless"]
    print(f"wrote {path}")
    print(f"cases={result['corpus']['n_cases']} summarizers={result['corpus']['n_summarizers']} "
          f"judges={result['corpus']['n_judges']}")
    print(f"NLI flags={nli['n_flagged_contradiction']} "
          f"by true label={nli['flagged_by_true_label']}")
    print(f"Syllabus present in {syl['n_containing_Syllabus']}/{syl['n_extracted_texts']} texts")
    print(f"Quon 'Arch Wireless': syllabus={quon.get('official_syllabus_mentions')} "
          f"oyez={quon['oyez_summary_mentions']}")
    print(f"README rows match judge(s): "
          f"{result['readme_vs_summary_stats']['readme_rows_match_only']}")
    return 0


def _print_json(obj: Any) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def cmd_fetch_corpus(args: argparse.Namespace) -> int:
    from sigma_val.corpus import fetch_corpus

    sys.stdout.reconfigure(encoding="utf-8")
    stats = fetch_corpus(args.manifest, args.raw_dir, args.processed_dir, args.stats,
                         args.models)
    print(f"cases={stats['n_cases']}/{stats['n_manifest_cases']} by_stratum="
          f"{stats['n_by_stratum']} all_splits_pass={stats['all_splits_pass']}")
    print(f"check_pass_counts={stats['check_pass_counts']}")
    if stats["failed_cases"] or not stats["all_splits_pass"]:
        print(f"FAILED: download/process={stats['failed_cases']} "
              f"split={stats['failing_cases']}", file=sys.stderr)
        return 2
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    from sigma_val.pipeline import run_preflight

    report = run_preflight(cfg_path=args.config, dry_run=args.dry_run)
    _print_json({k: v for k, v in report.items() if k != "smoke"} if args.dry_run else report)
    return 0 if args.dry_run or report.get("pass") else 2


def cmd_run_e1(args: argparse.Namespace) -> int:
    from sigma_val.pipeline import run_e1

    report = run_e1(args.scope, workers=args.workers, cfg_path=args.config)
    _print_json(report)
    if args.scope == "pilot":
        return 0 if report["g3"]["pass"] else 2
    return 0


def cmd_run_e1_batch(args: argparse.Namespace) -> int:
    from sigma_val.batch_runner import run_e1_batch

    report = run_e1_batch(
        args.scope, cfg_path=args.config, chunk_size=args.chunk_size, poll_s=args.poll_s
    )
    _print_json(report)
    return 0


def cmd_run_local_verifiers(args: argparse.Namespace) -> int:
    from sigma_val.pipeline import run_local_verifiers

    _print_json(run_local_verifiers(args.scope, cfg_path=args.config))
    return 0


def cmd_run_e2_screen(args: argparse.Namespace) -> int:
    from sigma_val.pipeline import run_e2_screen

    _print_json(run_e2_screen(cfg_path=args.config, workers=args.workers, scope=args.scope))
    return 0


def cmd_run_e2_probes(args: argparse.Namespace) -> int:
    from sigma_val.pipeline import run_e2_probes

    _print_json(run_e2_probes(args.items, cfg_path=args.config, workers=args.workers))
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from sigma_val.analysis import run_analysis

    out = run_analysis(cfg_path=args.config, scope=args.scope)
    brief = {k: out[k] for k in ("banner", "synthetic_selftest", "g5_integrity", "halted")
             if k in out}
    if "e1" in out:
        brief["e1_primary"] = out["e1"]["primary"]
        brief["e1_decision"] = out["e1"]["decision"]
    if "e2" in out:
        brief["e2_theta2"] = out["e2"]["theta2"]
    _print_json(brief)
    return 2 if "halted" in out else 0


def cmd_prompt_manifest(args: argparse.Namespace) -> int:
    from sigma_val.prompts import prompt_manifest

    _print_json(prompt_manifest())
    return 0


def cmd_freeze_manifest(args: argparse.Namespace) -> int:
    import hashlib

    from sigma_val.analysis import code_state
    from sigma_val.prompts import prompt_manifest

    files = ["PREREGISTRATION.md", "configs/models.yaml", "configs/e1_e2.yaml",
             "configs/pilot.yaml", "data/corpus_manifest.json", "data/corpus_stats.json",
             "src/sigma_val/prompts.py", *args.extra]
    out = {
        "files": {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        "prompts": prompt_manifest(),
        "code": code_state(),
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _print_json(out)
    return 0


def cmd_score_human_audit(args: argparse.Namespace) -> int:
    from sigma_val.analysis import score_human_audit
    from sigma_val.pipeline import load_config, read_jsonl, scope_dir, write_json

    cfg = load_config(args.config)
    e1_dir = scope_dir(cfg, "e1", "full")
    out = score_human_audit(Path(args.audit_dir), read_jsonl(e1_dir / "judgments.jsonl"),
                            read_jsonl(e1_dir / "claims.jsonl"), cfg["analysis"])
    write_json(Path(cfg["paths"]["results"]) / "analysis" / "human_audit_scores.json", out)
    _print_json(out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sigma-val", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch-corpus", help="download, extract, split and verify the corpus")
    p.add_argument("--manifest", default="data/corpus_manifest.json")
    p.add_argument("--raw-dir", default="data/raw_pdfs")
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--stats", default="data/corpus_stats.json")
    p.add_argument("--models", default="configs/models.yaml")
    p.set_defaults(func=cmd_fetch_corpus)

    p = sub.add_parser("preflight", help="Gate G0: smoke calls, cache, headroom, cost")
    p.add_argument("--config", default="configs/e1_e2.yaml")
    p.add_argument("--dry-run", action="store_true",
                   help="headroom and cost projection only; no API calls")
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("run-e1", help="E1 summaries, claims and dual-arm judging")
    p.add_argument("--scope", choices=["pilot", "full"], required=True)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--config", default="configs/e1_e2.yaml")
    p.set_defaults(func=cmd_run_e1)

    p = sub.add_parser("run-e1-batch", help="E1 via Anthropic & OpenAI Batch APIs (50% off)")
    p.add_argument("--scope", choices=["pilot", "full"], default="full")
    p.add_argument("--chunk-size", type=int, default=180)
    p.add_argument("--poll-s", type=float, default=15.0)
    p.add_argument("--config", default="configs/e1_e2.yaml")
    p.set_defaults(func=cmd_run_e1_batch)

    p = sub.add_parser("run-local-verifiers", help="MiniCheck + DeBERTa over BM25 top-5")
    p.add_argument("--scope", choices=["pilot", "full"], required=True)
    p.add_argument("--config", default="configs/e1_e2.yaml")
    p.set_defaults(func=cmd_run_local_verifiers)

    p = sub.add_parser("run-e2-screen", help="E2 discovery, patch checks, blinded reader")
    p.add_argument("--scope", choices=["pilot", "full"], default="full")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--config", default="configs/e1_e2.yaml")
    p.set_defaults(func=cmd_run_e2_screen)

    p = sub.add_parser("run-e2-probes", help="E2 arms A/B/C, mention scan, classifier")
    p.add_argument("--items", default="results/e2/e2_items_approved.jsonl")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--config", default="configs/e1_e2.yaml")
    p.set_defaults(func=cmd_run_e2_probes)

    p = sub.add_parser("analyze", help="G5 checks, self-test, preregistered analysis")
    p.add_argument("--scope", choices=["full"], default="full",
                   help="full only: the pilot is estimand-masked and never analysed")
    p.add_argument("--config", default="configs/e1_e2.yaml")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("freeze-manifest", help="hash frozen artefacts (prereg tag)")
    p.add_argument("--out", default="FROZEN_ARTIFACTS.json")
    p.add_argument("--extra", nargs="*", default=[], help="additional files to hash")
    p.set_defaults(func=cmd_freeze_manifest)

    p = sub.add_parser("score-human-audit", help="Gate G7 estimates from labelled workbooks")
    p.add_argument("--audit-dir", default="results/human_audit")
    p.add_argument("--config", default="configs/e1_e2.yaml")
    p.set_defaults(func=cmd_score_human_audit)

    p = sub.add_parser("prompt-manifest", help="print SHA256 of every frozen prompt/schema")
    p.set_defaults(func=cmd_prompt_manifest)

    p = sub.add_parser("verify-gpu", help="check CUDA and run DeBERTa / MiniCheck sanity tests")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--n-bench", type=int, default=64, help="pairs in the throughput run")
    p.add_argument("--out", default=None, help="optional JSON report path")
    p.set_defaults(func=cmd_verify_gpu)

    p = sub.add_parser("audit-v01", help="audit the v0.1 hackathon outputs")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--oyez", default="oyez-data")
    p.add_argument("--readme", default="README.md")
    p.add_argument("--raw-pdfs", default=None, help="PDF directory (default: --oyez)")
    p.add_argument("--out", default="results/v01_audit/v01_diagnostics.json")
    p.set_defaults(func=cmd_audit_v01)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

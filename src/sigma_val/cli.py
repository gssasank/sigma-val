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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sigma-val", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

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

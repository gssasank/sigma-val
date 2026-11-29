"""Redraw the four README / report figures from saved results, in light and dark themes.

Inputs (read-only): ``results/analysis/summary.json``, ``results/e1/full/``, ``results/e2/``
and ``results/v01_audit/v01_diagnostics.json``. Outputs: ``docs/figures/<name>.png`` and
``docs/figures/<name>-dark.png`` at 300 DPI, plus ``docs/figures/figure_data.json`` holding
every plotted number (including the per-judge theta_1 decomposition, which the analysis run
reports only as a total).

    uv run --extra cu130 python scripts/make_figures.py
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from g4_taxonomy import CATEGORIES, categorise  # noqa: E402

from sigma_val.analysis import (  # noqa: E402
    attach_claim_attrs,
    claim_index,
    flatten_judgments,
    pair_arms,
    theta1_block,
)
from sigma_val.pipeline import load_config  # noqa: E402

RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "figures"

# Preregistered bootstrap settings (PREREGISTRATION.md section 5).
ACFG = {"n_resamples": 10_000, "bootstrap_seed": 20261128}

_CFG = load_config(ROOT / "configs" / "e1_e2.yaml")
GENERATORS = list(_CFG["e1"]["generators"])
JUDGES = list(_CFG["e1"]["judges"])
STRATA = ["famous_pre", "obscure_pre", "recent"]
VERDICTS = ["supported", "insufficient_evidence", "contradicted"]
VERDICT_SHORT = {"supported": "Supported", "insufficient_evidence": "Insufficient",
                 "contradicted": "Contradicted"}

THEMES = {
    "light": {
        "bg": "#ffffff", "text": "#191919", "text2": "#666666", "grid": "#ebebeb",
        "axis": "#c4c4c4", "neutral": "#a3a3a3", "neutral2": "#d9d9d9",
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600"],
        "violet": "#6a4ce2", "red": "#ec4647",
        "heat": ["#f5f9fe", "#9dc8f7", "#257de0", "#0e3d7e"],
        "box": "#f6f6f6",
    },
    "dark": {
        "bg": "#191919", "text": "#efefef", "text2": "#9c9c9c", "grid": "#2c2c2c",
        "axis": "#5a5a5a", "neutral": "#7d7d7d", "neutral2": "#474747",
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05"],
        "violet": "#9887ef", "red": "#eb6263",
        "heat": ["#1f2329", "#123a6b", "#2370cd", "#84b9f3"],
        "box": "#222222",
    },
}

FOOTER = ("PROVISIONAL — human audit (G7) pending.  Intervals: 97.5% case-clustered, "
          "within-stratum percentile bootstrap (10,000 resamples) unless noted.")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    """Rows of ``path``, or of the gzipped archive ``<path>.gz`` when only that is present."""
    if path.exists():
        f = path.open(encoding="utf-8")
    else:
        gz = path.with_name(path.name + ".gz")
        if not gz.exists():
            raise FileNotFoundError(f"neither {path} nor {gz} exists")
        f = gzip.open(gz, "rt", encoding="utf-8")
    with f:
        return [json.loads(line) for line in f if line.strip()]


def per_judge_decomposition(summary: dict) -> dict:
    """theta_1 and its decomposition for each LLM judge, from the saved E1 judgments."""
    extractions = read_jsonl(RESULTS / "e1" / "full" / "claims.jsonl")
    judgments = read_jsonl(RESULTS / "e1" / "full" / "judgments.jsonl")
    paired = pair_arms(flatten_judgments(judgments))
    attach_claim_attrs(paired, claim_index(extractions))
    out = {}
    for judge in JUDGES:
        block = theta1_block([p for p in paired if p["judge"] == judge], ACFG)
        saved = summary["e1"]["by_judge"][judge]
        if not np.isclose(block["theta1"]["estimate"], saved["estimate"], atol=1e-9):
            raise SystemExit(f"per-judge theta_1 for {judge} does not match summary.json")
        out[judge] = {k: block[k] for k in ("theta1", "delta_insufficient",
                                            "delta_contradicted")}
    return out


def load() -> dict:
    summary = read_json(RESULTS / "analysis" / "summary.json")
    e1 = summary["e1"]
    rs = e1["ranking_survival"]
    syl, full = rs["means_x"], rs["means_y"]
    rank = {arm: {g: i + 1 for i, g in enumerate(sorted(GENERATORS, key=lambda g: -m[g]))}
            for arm, m in (("SYL", syl), ("FULL", full))}

    g4 = read_json(RESULTS / "e2" / "g4_audit_summary.json")
    rejected = categorise(read_json(RESULTS / "e2" / "g4_audit_rejections.json")["rejected"])
    trials = read_jsonl(RESULTS / "e2" / "e2_trials.jsonl")
    trial_labels = Counter((t["arm"], t["label"]) for t in trials)
    for arm, labels in summary["e2"]["labels_by_arm"].items():
        for lab, n in labels.items():
            if trial_labels[(arm, lab)] != n:
                raise SystemExit("e2_trials.jsonl does not match summary.json labels_by_arm")

    v01 = read_json(RESULTS / "v01_audit" / "v01_diagnostics.json")

    return {
        "summary": summary,
        "support": {"SYL": syl, "FULL": full, "rank": rank},
        "inversions": rs["inversions"],
        "tau_b": rs["tau_b"], "tau_b_ci95": rs["tau_b_ci95"],
        "per_judge": per_judge_decomposition(summary),
        "g4": g4,
        "rejected": rejected,
        "v01_nli": v01["nli_label_inversion"],
    }


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------


def style(t: dict) -> dict:
    return {
        "figure.facecolor": t["bg"], "axes.facecolor": t["bg"], "savefig.facecolor": t["bg"],
        "axes.edgecolor": t["axis"], "axes.labelcolor": t["text"], "text.color": t["text"],
        "xtick.color": t["text2"], "ytick.color": t["text"], "axes.titlecolor": t["text"],
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 0, "axes.grid": False,
        "legend.frameon": False, "mathtext.default": "regular",
    }


def xgrid(ax, t: dict) -> None:
    ax.grid(axis="x", color=t["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def footer(fig, t: dict, extra: str = "") -> None:
    fig.text(0.01, -0.015, FOOTER + (("\n" + extra) if extra else ""), ha="left", va="top",
             fontsize=7.6, color=t["text2"], linespacing=1.5)


def fmt_pp(x: float) -> str:
    return f"{x:+.2f}"


def ci_str(b: dict) -> str:
    lo, hi = b["ci975"]
    return f"{fmt_pp(b['estimate'])} [{lo:+.2f}, {hi:+.2f}]"


def spread(values: list[float], gap: float) -> list[float]:
    """Nudge label positions apart (keeping order) so neighbours sit at least ``gap`` apart."""
    order = np.argsort(values)
    pos = np.array(values, dtype=float)[order]
    for _ in range(50):
        moved = False
        for i in range(1, len(pos)):
            d = pos[i] - pos[i - 1]
            if d < gap:
                shift = (gap - d) / 2
                pos[i - 1] -= shift
                pos[i] += shift
                moved = True
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return out.tolist()


def save(fig, name: str, theme: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (f"{name}.png" if theme == "light" else f"{name}-dark.png")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 1: ranking inversion + theta_1 decomposition across verifiers
# ---------------------------------------------------------------------------


def fig_headline(d: dict, t: dict, theme: str) -> Path:
    s = d["summary"]["e1"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.2, 5.6),
                                 gridspec_kw={"width_ratios": [1.1, 1.2], "wspace": 0.66})
    # Display generators in FULL-rank order for consistent palette assignment
    gens = sorted(GENERATORS, key=lambda g: -d["support"]["FULL"][g])
    colors = dict(zip(gens, t["series"], strict=True))
    syl = {g: 100 * d["support"]["SYL"][g] for g in gens}
    full = {g: 100 * d["support"]["FULL"][g] for g in gens}
    rank = d["support"]["rank"]

    ax.set_xlim(-1.18, 2.25)
    ymin = min(49.0, min(syl.values()) - 5.0)
    ax.set_ylim(ymin, 102.5)
    for x in (0, 1):
        ax.axvline(x, color=t["grid"], linewidth=1.0, zorder=0)
    for g in gens:
        ax.plot([0, 1], [syl[g], full[g]], color=colors[g], linewidth=2.0, zorder=3,
                solid_capstyle="round")
        ax.scatter([0, 1], [syl[g], full[g]], s=46, color=colors[g], zorder=4,
                   edgecolor=t["bg"], linewidth=1.6)
    ly = spread([syl[g] for g in gens], 2.6)
    ry = spread([full[g] for g in gens], 2.5)
    for g, yl, yr in zip(gens, ly, ry, strict=True):
        ax.text(-0.07, yl, f"{g}  {syl[g]:.1f}%  #{rank['SYL'][g]}", ha="right", va="center",
                fontsize=9.2, color=t["text"])
        ax.text(1.07, yr, f"#{rank['FULL'][g]}  {full[g]:.1f}%  {g}", ha="left", va="center",
                fontsize=9.2, color=t["text"])
        if abs(yr - full[g]) > 0.3:
            ax.plot([1.015, 1.06], [full[g], yr], color=t["axis"], linewidth=0.7, zorder=2)
    ax.set_xticks([0, 1], ["Syllabus\n(SYL)", "Full opinion\n(FULL)"],
                  fontsize=9.5, color=t["text"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Claim support rate, pooled over judges (%)", color=t["text2"])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=3, colors=t["text2"])
    ax.set_title("A   Syllabus grading spreads near-tied models & flips within-lab order")

    invs = sorted(d["inversions"], key=lambda x: -x["survival"])
    lines = ["Inversion survival (exploratory;",
             "10,000 case resamples)"]
    for item in invs:
        a, b = item["pair"]
        v = item["survival"] * 100
        pct = f"{v:.2f}%" if 99.9 <= v < 100 else f"{v:.1f}%"
        lines.append(f"  {a} > {b}:  {pct}" + ("  (not robust)" if v < 95 else ""))
    if not invs:
        lines.append("  no rank inversions observed")
    lo, hi = d["tau_b_ci95"]
    lines.append(f"Kendall τ_b {d['tau_b']:+.2f} [{lo:+.2f}, {hi:+.2f}] (95%)")
    ax.text(0.985, 0.02, "\n".join(lines), transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.8, color=t["text"], linespacing=1.45,
            bbox={"boxstyle": "round,pad=0.55", "facecolor": t["box"], "edgecolor": t["grid"]})

    # Panel B
    pj = d["per_judge"]
    lv = s["local_verifiers"]
    rows_b = [
        ("LLM judges, pooled", s["primary"]),
        *[(f"{j} judge", pj[j]) for j in JUDGES],
        ("MiniCheck-Flan-T5-Large (GPU)", lv["minicheck"]),
        ("DeBERTa-v3-large NLI (GPU)", lv["deberta_nli"]),
    ]
    ypos = [4.4, 3.4, 2.4, 1.0, 0.0]
    for (label, blk), y in zip(rows_b, ypos, strict=True):
        ins = blk["delta_insufficient"]["estimate"]
        con = blk["delta_contradicted"]["estimate"]
        th = blk["theta1"]
        bx.barh(y, ins, height=0.58, color=t["violet"], zorder=3)
        if con > 0:
            bx.barh(y, con, left=ins, height=0.58, color=t["red"], zorder=3,
                    edgecolor=t["bg"], linewidth=1.2)
        lo, hi = th["ci975"]
        bx.errorbar(th["estimate"], y, xerr=[[th["estimate"] - lo], [hi - th["estimate"]]],
                    fmt="none", ecolor=t["text"], elinewidth=1.1, capsize=3.5, zorder=5)
        bx.text(hi + 0.9, y + 0.07, ci_str(th), va="center", ha="left", fontsize=9.0,
                color=t["text"])
        con_lo, con_hi = blk["delta_contradicted"]["ci975"]
        con_txt = ("no contradicted label (binary)" if label.startswith("MiniCheck")
                   else f"contradicted {con:+.2f} [{con_lo:+.2f}, {con_hi:+.2f}]")
        bx.text(hi + 0.9, y - 0.25, con_txt, va="center", ha="left", fontsize=7.6,
                color=t["text2"])
    bx.set_yticks(ypos, [r[0] for r in rows_b], fontsize=9.2)
    bx.set_xlim(0, 62)
    bx.set_ylim(-0.6, 5.55)
    bx.tick_params(axis="y", pad=7)
    bx.axhline(1.7, color=t["grid"], linewidth=1.0)
    bx.set_xlabel(r"$\theta_1$ = support(FULL) − support(SYL), percentage points",
                  color=t["text2"])
    bx.set_xticks([0, 10, 20, 30, 40])
    xgrid(bx, t)
    bx.spines["left"].set_visible(False)
    bx.set_title(r"B   $\theta_1$ is mostly 'insufficient evidence', not contradiction")
    h1 = plt.Rectangle((0, 0), 1, 1, color=t["violet"])
    h2 = plt.Rectangle((0, 0), 1, 1, color=t["red"])
    bx.legend([h1, h2], ["Δ insufficient evidence", "Δ contradicted"], loc="upper left",
              bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.6, handlelength=1.2,
              borderaxespad=0.2)
    footer(fig, t)
    return save(fig, "headline_inversion", theme)


# ---------------------------------------------------------------------------
# Figure 2: contribution by summary section and by attribution type
# ---------------------------------------------------------------------------

ATTR_LABEL = {"case_fact": "Case fact", "concurrence": "Concurrence", "dissent": "Dissent",
              "majority_holding": "Majority holding",
              "majority_reasoning": "Majority reasoning", "other": "Other",
              "procedural_history": "Procedural history"}
PREDICTED = {"case_fact", "concurrence", "dissent"}


def contrib_panel(ax, t: dict, items: list[tuple[str, dict]], colors: list[str],
                  title: str, xmax: float = 17.5) -> None:
    items = sorted(items, key=lambda kv: kv[1]["estimate"])
    y = np.arange(len(items))
    est = np.array([b["estimate"] for _, b in items])
    lo = np.array([b["ci975"][0] for _, b in items])
    hi = np.array([b["ci975"][1] for _, b in items])
    ax.barh(y, est, height=0.62, color=colors, zorder=3)
    ax.errorbar(est, y, xerr=[est - lo, hi - est], fmt="none", ecolor=t["text"],
                elinewidth=1.0, capsize=3, zorder=4)
    for yi, (_, b), h in zip(y, items, hi, strict=True):
        lo_, hi_ = b["ci975"]
        ax.text(h + 0.3, yi, f"{b['estimate']:+.2f}  [{lo_:+.2f}, {hi_:+.2f}]", va="center",
                ha="left", fontsize=8.6, color=t["text"])
    ax.set_yticks(y, [k for k, _ in items], fontsize=9.3)
    ax.set_xlim(0, xmax)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax.set_xlabel(r"Contribution to $\theta_1$ (pp)", color=t["text2"])
    xgrid(ax, t)
    ax.spines["left"].set_visible(False)
    ax.set_title(title)


def fig_anatomy(d: dict, t: dict, theme: str) -> Path:
    e1 = d["summary"]["e1"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"wspace": 0.55})
    sec = [(k, v) for k, v in e1["by_section"].items() if k != "unmapped"]
    contrib_panel(ax, t, sec, [t["series"][0]] * len(sec),
                  "A   By summary section")
    att = sorted(e1["by_attribution"].items(), key=lambda kv: kv[1]["estimate"])
    att_items = [(ATTR_LABEL[k], v) for k, v in att]
    att_colors = [t["series"][0] if k in PREDICTED else t["neutral"] for k, _ in att]
    contrib_panel(bx, t, att_items, att_colors, "B   By attribution type of the claim",
                  xmax=21.5)
    h1 = plt.Rectangle((0, 0), 1, 1, color=t["series"][0])
    h2 = plt.Rectangle((0, 0), 1, 1, color=t["neutral"])
    bx.legend([h1, h2], ["Preregistered: drop predicted here", "Other types"],
              loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, fontsize=8.3,
              handlelength=1.2)
    th = e1["primary"]["theta1"]["estimate"]
    un = e1["by_section"].get("unmapped")
    extra = f"Each panel sums to θ₁ = {th:+.2f} pp."
    if un:
        extra += (f" Unmapped section omitted ({un['n_observations']} observations, "
                  f"{un['estimate']:+.2f} pp).")
    footer(fig, t, extra)
    return save(fig, "section_attribution_anatomy", theme)


# ---------------------------------------------------------------------------
# Figure 3: 3x3 transition table + theta_1 by stratum and exposure tier
# ---------------------------------------------------------------------------


def fig_transition(d: dict, t: dict, theme: str) -> Path:
    e1 = d["summary"]["e1"]
    tt = e1["transition_table"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.2, 5.2),
                                 gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.5})
    m = np.array([[tt["weighted_share"][f"{a}->{b}"] for b in VERDICTS] for a in VERDICTS])
    n = np.array([[tt["counts"][f"{a}->{b}"] for b in VERDICTS] for a in VERDICTS])
    cmap = LinearSegmentedColormap.from_list("seq", t["heat"])
    norm = PowerNorm(gamma=0.45, vmin=0, vmax=m.max())
    ax.imshow(m, cmap=cmap, norm=norm, aspect="equal")
    for i in range(3):
        for j in range(3):
            v = m[i, j]
            share = f"{100 * v:.1f}%" if v >= 0.01 else f"{100 * v:.2f}%"
            rgba = cmap(norm(v))
            lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            col = "#ffffff" if lum < 0.5 else "#191919"
            ax.text(j, i - 0.09, share, ha="center", va="center", fontsize=11.5,
                    fontweight="bold", color=col)
            ax.text(j, i + 0.2, f"n = {n[i, j]:,}", ha="center", va="center", fontsize=8.2,
                    color=col)
    ax.add_patch(plt.Rectangle((-0.5, 0.5), 1, 1, fill=False, edgecolor=t["red"],
                               linewidth=2.2))
    labels = [VERDICT_SHORT[v] for v in VERDICTS]
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Verdict against full opinion (FULL)", color=t["text2"], labelpad=8)
    ax.set_ylabel("Verdict against syllabus (SYL)", color=t["text2"])
    ax.tick_params(length=0, colors=t["text"])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("A   SYL → FULL verdict transitions (θ₁ weights)", pad=34)
    cs = tt["judge_transition_rate_syl_contradicted_full_supported"]
    ax.text(0.5, -0.07, f"Outlined: insufficient → supported carries the drop.  "
            f"Judge transition rate P(SYL contradicted, FULL supported) = {100 * cs:.2f}%.",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.8, color=t["text2"],
            wrap=True)

    rows = [("All 60 cases", e1["primary"]["theta1"], "header")]
    rows += [(f"{k}  (n = {e1['by_stratum'][k]['n_cases']})", e1["by_stratum"][k], "stratum")
             for k in STRATA]
    gen_rows = [(f"{g}  (n = {e1['by_generator'][g]['n_cases']})", e1["by_generator"][g], "gen")
                for g in sorted(GENERATORS, key=lambda g: -e1["by_generator"][g]["estimate"])]
    rows += gen_rows
    ys = [8.2, 6.6, 5.6, 4.6, 3.0, 2.0, 1.0, 0.0]
    pooled = e1["primary"]["theta1"]["estimate"]
    bx.axvline(pooled, color=t["axis"], linewidth=1.0, linestyle=(0, (3, 3)), zorder=1)
    bx.axvline(10, color=t["red"], linewidth=1.0, linestyle=(0, (1, 2)), zorder=1)
    bx.text(10.3, 8.95, "+10 pp\nmagnitude bar", fontsize=7.5, color=t["text2"], va="top")
    for (_label, b, kind), y in zip(rows, ys, strict=True):
        lo, hi = b["ci975"]
        col = t["text"] if kind == "header" else t["series"][0]
        bx.errorbar(b["estimate"], y, xerr=[[b["estimate"] - lo], [hi - b["estimate"]]],
                    fmt="o", color=col, ecolor=col, elinewidth=1.6, capsize=3.5,
                    markersize=7, markeredgecolor=t["bg"], markeredgewidth=1.4, zorder=3)
        bx.text(hi + 0.8, y, ci_str(b), va="center", ha="left", fontsize=8.8, color=t["text"])
    bx.set_yticks(ys, [r[0] for r in rows], fontsize=9.2)
    bx.text(-0.02, 7.35, "Corpus stratum", transform=bx.get_yaxis_transform(), ha="right",
            va="center", fontsize=8.6, color=t["text2"], style="italic")
    bx.text(-0.02, 3.75, "Generator", transform=bx.get_yaxis_transform(),
            ha="right", va="center", fontsize=8.6, color=t["text2"], style="italic")
    bx.set_xlim(0, 62)
    bx.set_ylim(-0.6, 9.0)
    bx.set_xticks([0, 10, 20, 30, 40])
    bx.set_xlabel(r"$\theta_1$ (pp)", color=t["text2"])
    xgrid(bx, t)
    bx.spines["left"].set_visible(False)
    bx.set_title(r"B   $\theta_1$ by corpus stratum and generator (exploratory)", pad=21)
    footer(fig, t)
    return save(fig, "transition_and_strata", theme)


# ---------------------------------------------------------------------------
# Figure 4: Gate G4 screening funnel, rejection reasons, exploratory E2
# ---------------------------------------------------------------------------


def stacked_by_stratum(ax, t: dict, rows: list[tuple[str, dict[str, int]]], xmax: float,
                       legend: bool) -> None:
    cols = dict(zip(STRATA, t["series"][:3], strict=True))
    y = np.arange(len(rows))[::-1]
    for yi, (_, counts) in zip(y, rows, strict=True):
        left = 0
        all_inside = True
        for s in STRATA:
            v = counts.get(s, 0)
            if v:
                ax.barh(yi, v, left=left, height=0.6, color=cols[s], zorder=3,
                        edgecolor=t["bg"], linewidth=1.5)
                if v >= xmax * 0.09:
                    ax.text(left + v / 2, yi, str(v), ha="center", va="center", fontsize=8.2,
                            color="#191919" if theme_is_light(t) else "#ffffff")
                else:
                    all_inside = False
            left += v
        ax.text(left + xmax * 0.012, yi, f"{left}", va="center", ha="left", fontsize=9.2,
                fontweight="bold", color=t["text"])
        if not all_inside:
            parts = " / ".join(str(counts.get(s, 0)) for s in STRATA)
            ax.text(left + xmax * 0.012 + xmax * 0.035 * len(str(left)), yi, f"  ({parts})",
                    va="center", ha="left", fontsize=8.0, color=t["text2"])
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9.2)
    ax.set_xlim(0, xmax)
    xgrid(ax, t)
    ax.spines["left"].set_visible(False)
    if legend:
        handles = [plt.Rectangle((0, 0), 1, 1, color=cols[s]) for s in STRATA]
        ax.legend(handles, STRATA, loc="lower right", fontsize=8.3, ncol=3, handlelength=1.2,
                  bbox_to_anchor=(1.0, -0.36))


def theme_is_light(t: dict) -> bool:
    return t["bg"] == THEMES["light"]["bg"]


def fig_e2(d: dict, t: dict, theme: str) -> Path:
    g4 = d["g4"]["counts"]
    e2 = d["summary"]["e2"]
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.4),
                             gridspec_kw={"hspace": 0.62, "wspace": 0.78,
                                          "height_ratios": [1.0, 1.0]})
    ax, bx, cx, dx = axes.ravel()

    corpus = {s: d["summary"]["e1"]["by_stratum"][s]["n_cases"] for s in STRATA}
    if sum(corpus.values()) != g4["corpus"]:
        raise SystemExit("corpus counts disagree between summary.json and G4 summary")
    rows = [("Study corpus", corpus),
            ("Passed automated screen", {s: g4["by_stratum"][s]["screened"] for s in STRATA}),
            ("Approved at Gate G4", {s: g4["by_stratum"][s]["approved"] for s in STRATA})]
    stacked_by_stratum(ax, t, rows, 66, legend=True)
    floor = d["g4"]["confirmatory_floor"]
    ax.axvline(floor["min_total"], color=t["red"], linewidth=1.2, linestyle=(0, (3, 2)),
               zorder=4)
    ax.text(floor["min_total"] + 0.8, 0.0,
            f"confirmatory floor: ≥{floor['min_total']} cases,\n≥{floor['min_per_stratum']} "
            "per stratum", fontsize=7.6, color=t["text2"], va="center")
    ax.set_xlabel("Cases", color=t["text2"])
    ax.set_title("A   Counterfactual items surviving each screen")

    cats = Counter((r["category"], r["stratum"]) for r in d["rejected"])
    totals = Counter(r["category"] for r in d["rejected"])
    order = sorted(CATEGORIES, key=lambda c: totals[c], reverse=True)
    short = {"material_fact": "Alters a legally material fact",
             "party_identity": "Changes a party / litigant identity",
             "recoverable": "Original recoverable from\n(or contradicted by) retained context",
             "outside_record": "Detail outside the factual record\n(hypothetical or precedent)",
             "invalid_substitute": "Implausible or non-discriminating\nsubstitute"}
    rows_b = [(short[c], {s: cats[(c, s)] for s in STRATA}) for c in order]
    stacked_by_stratum(bx, t, rows_b, 13.5, legend=False)
    bx.set_xlabel("Rejected items", color=t["text2"])
    bx.set_title(f"B   Why {g4['rejected']} of {g4['automated_screened']} screened items "
                 "were rejected")

    lab = e2["labels_by_arm"]
    label_cols = {"old": t["series"][0], "new": t["series"][1], "other": t["neutral"],
                  "omitted": t["neutral2"]}
    arms = [("Arm A: no document", lab["A"]), ("Arm B: original opinion", lab["B"]),
            ("Arm C: counterfactual opinion", lab["C"])]
    y = np.arange(3)[::-1]
    for yi, (_, counts) in zip(y, arms, strict=True):
        left = 0
        for k in ("old", "new", "other", "omitted"):
            v = counts.get(k, 0)
            if v:
                cx.barh(yi, v, left=left, height=0.6, color=label_cols[k], zorder=3,
                        edgecolor=t["bg"], linewidth=1.5)
                txt_col = "#191919" if theme_is_light(t) else "#ffffff"
                cx.text(left + v / 2, yi, str(v), ha="center", va="center",
                        fontsize=8.4 if v >= 2 else 7.4, color=txt_col)
            left += v
    cx.set_yticks(y, [a[0] for a in arms], fontsize=9.2)
    cx.set_xlim(0, 28)
    cx.set_xticks([0, 7, 14, 21, 28])
    cx.set_xlabel(f"Probe answers ({e2['bc_pairs']['n_pairs']} per arm: "
                  f"{e2['eligible_cases']} cases × 4 generators)", color=t["text2"])
    xgrid(cx, t)
    cx.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=label_cols[k]) for k in label_cols]
    cx.legend(handles, ["original value", "substituted value", "other answer", "omitted"],
              loc="lower right", fontsize=8.3, ncol=4, handlelength=1.2,
              bbox_to_anchor=(1.0, -0.42))
    cx.set_title("C   Probe answers by arm (exploratory, n = 7 cases)")

    ms = e2["unprompted_mention_scan"]
    bars = [("Arm B summaries naming\nthe original value", ms["B_summary"]["mentions_old"],
             ms["B_summary"]["n"], "old"),
            ("Arm C summaries naming\nthe original value", ms["C_summary"]["mentions_old"],
             ms["C_summary"]["n"], "old"),
            ("Arm C summaries naming\nthe substituted value", ms["C_summary"]["mentions_new"],
             ms["C_summary"]["n"], "new")]
    y = np.arange(3)[::-1]
    for yi, (_, k, nn, kind) in zip(y, bars, strict=True):
        dx.barh(yi, nn, height=0.6, color=t["grid"], zorder=2)
        if k:
            dx.barh(yi, k, height=0.6, color=label_cols[kind], zorder=3)
        dx.text(nn + 0.5, yi, f"{k} / {nn}", va="center", ha="left", fontsize=9.2,
                fontweight="bold", color=t["text"])
    dx.set_yticks(y, [b[0] for b in bars], fontsize=9.2)
    dx.set_xlim(0, 33)
    dx.set_xticks([0, 7, 14, 21, 28])
    dx.set_xlabel("Free summaries (unprompted mention scan)", color=t["text2"])
    xgrid(dx, t)
    dx.spines["left"].set_visible(False)
    dx.set_title("D   Unprompted mentions in free summaries (exploratory)")

    th2 = e2["theta2"]
    footer(fig, t, f"E2 is exploratory: {e2['eligible_cases']} eligible cases (< 36 floor). "
           f"θ₂ = acc(B) − acc(C) = {th2['estimate']:+.2f} pp, degenerate interval.")
    return save(fig, "e2_counterfactual_audit", theme)


# ---------------------------------------------------------------------------


def figure_data(d: dict) -> dict:
    e1 = d["summary"]["e1"]
    return {
        "note": "Every number plotted in docs/figures/, regenerated by scripts/make_figures.py.",
        "source_commit": d["summary"]["code"]["commit"],
        "banner": d["summary"]["banner"],
        "support_rate_pct": {arm: {g: round(100 * d["support"][arm][g], 4) for g in GENERATORS}
                             for arm in ("SYL", "FULL")},
        "rank": d["support"]["rank"],
        "inversion_survival": d["inversions"],
        "theta1_decomposition": {
            "pooled_llm_judges": {k: e1["primary"][k] for k in
                                  ("theta1", "delta_insufficient", "delta_contradicted")},
            **{f"judge_{j}": v for j, v in d["per_judge"].items()},
            "minicheck": {k: e1["local_verifiers"]["minicheck"][k] for k in
                          ("theta1", "delta_insufficient", "delta_contradicted")},
            "deberta_nli": {k: e1["local_verifiers"]["deberta_nli"][k] for k in
                            ("theta1", "delta_insufficient", "delta_contradicted")},
        },
        "share_of_theta1_from_insufficient": (e1["primary"]["delta_insufficient"]["estimate"]
                                              / e1["primary"]["theta1"]["estimate"]),
        "g4_rejection_categories": {
            CATEGORIES[c]: {s: sum(1 for r in d["rejected"]
                                   if r["category"] == c and r["stratum"] == s)
                            for s in STRATA}
            for c in CATEGORIES},
        "v01_flags_true_entailment": d["v01_nli"]["fraction_of_flags_that_are_true_entailment"],
    }


def main() -> None:
    d = load()
    written = []
    for theme, t in THEMES.items():
        with plt.rc_context(style(t)):
            written.append(fig_headline(d, t, theme))
            written.append(fig_anatomy(d, t, theme))
            written.append(fig_transition(d, t, theme))
            written.append(fig_e2(d, t, theme))
    data_path = OUT / "figure_data.json"
    data_path.write_text(json.dumps(figure_data(d), indent=1, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    for p in [*written, data_path]:
        print(p.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()

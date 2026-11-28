# ∑val results — PROVISIONAL — human audit pending

Generated 2026-11-28T12:10:17+00:00 from commit `b84ead3ceb106df6596b2f534f77bd4935d87439`.

All intervals: case-clustered within-stratum bootstrap, 97.5% percentile.

## G5 integrity

Hard blockers failed: none.
Diagnostic warnings: retry_imbalance_flagged (retry asymmetry: SYL-only 24, FULL-only 46, McNemar p = 0.01153, sign-flip p = 0.004229).

## E1 primary: syllabus-induced support-rate drop (pp)

| Quantity | Estimate [97.5% CI] |
|---|---|
| θ₁ = S_FULL − S_SYL | +36.34 [+34.02, +38.56] |
| Δ_insufficient | +35.89 [+33.59, +38.12] |
| Δ_contradicted | +0.45 [+0.24, +0.67] |

Direction: supports the predicted direction (theta_1 > 0). Magnitude vs +10 pp: entirely above +10 pp.

### 3×3 transition table (rows SYL, columns FULL; θ₁ weights)

| SYL \ FULL | supported | insufficient_evidence | contradicted |
|---|---|---|---|
| supported | 0.5877 | 0.0107 | 0.0006 |
| insufficient_evidence | 0.3699 | 0.0180 | 0.0028 |
| contradicted | 0.0048 | 0.0031 | 0.0022 |

### Contribution to θ₁ by summary section

| Section | Contribution (pp) |
|---|---|
| Case | +0.32 [+0.10, +0.56] |
| Factual Background | +10.32 [+9.07, +11.59] |
| Holding and Disposition | +0.93 [+0.64, +1.23] |
| Procedural History | +6.45 [+5.47, +7.51] |
| Question Presented | +1.17 [+0.91, +1.44] |
| Reasoning of the Court | +7.06 [+6.00, +8.19] |
| Separate Opinions | +10.10 [+8.26, +11.86] |
| unmapped | +0.00 [+0.00, +0.00] (degenerate) |

### Contribution to θ₁ by attribution type

| Attribution | Contribution (pp) |
|---|---|
| case_fact | +9.93 [+8.74, +11.13] |
| concurrence | +6.15 [+4.50, +7.90] |
| dissent | +4.35 [+3.01, +5.69] |
| majority_holding | +0.95 [+0.67, +1.26] |
| majority_reasoning | +7.18 [+6.12, +8.30] |
| other | +0.85 [+0.57, +1.14] |
| procedural_history | +6.93 [+5.90, +8.03] |

### θ₁ by stratum (exploratory)

| Group | θ₁ |
|---|---|
| famous_pre | +39.12 [+35.40, +42.68] |
| obscure_pre | +38.79 [+34.99, +42.64] |
| recent | +31.12 [+26.70, +35.51] |

### θ₁ by generator (exploratory)

| Group | θ₁ |
|---|---|
| haiku45 | +35.50 [+32.78, +38.20] |
| mini54 | +29.80 [+26.82, +32.68] |
| opus55 | +43.61 [+41.02, +46.17] |
| sol62 | +36.41 [+33.44, +39.21] |

### θ₁ by judge (exploratory)

| Group | θ₁ |
|---|---|
| gpt55 | +36.90 [+34.56, +39.15] |
| sonnet55 | +35.79 [+33.44, +38.04] |

### θ₁ by exposure tier (exploratory)

| Group | θ₁ |
|---|---|
| possibly_seen | +37.58 [+35.23, +39.83] |
| provably_unseen | +27.40 [+22.55, +32.37] |

## E2 document adherence (exploratory (fewer than 36 eligible cases or fewer than 10 in a stratum))

| Quantity | Estimate [97.5% CI] |
|---|---|
| θ₂ = acc(B) − acc(C) | +0.00 [+0.00, +0.00] (degenerate) |
| acc(B) | +100.00 [+100.00, +100.00] (degenerate) |
| acc(C) | +100.00 [+100.00, +100.00] (degenerate) |

- R = P(C = old): 0.000 [0.000, 0.000] (degenerate); 28 trials, 7 distinct cases
- R | A = old: 0.000 [0.000, 0.000] (degenerate); 13 trials, 6 distinct cases

Decision: degenerate interval (flagged); direction not assessed. Eligible cases: 7.

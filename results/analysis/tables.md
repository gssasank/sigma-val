# ∑val results — PROVISIONAL — human audit pending

Generated 2026-11-29T01:11:07+00:00 from commit `abfe31fbe3f65b0464d44ecfe7945e663f471202`.

All intervals: case-clustered within-stratum bootstrap, 97.5% percentile.

## G5 integrity

Hard blockers failed: none.
Diagnostic warnings: none (retry asymmetry: SYL-only 65, FULL-only 91, McNemar p = 0.04498, sign-flip p = 0.03976).

## E1 primary: syllabus-induced support-rate drop (pp)

| Quantity | Estimate [97.5% CI] |
|---|---|
| θ₁ = S_FULL − S_SYL | +37.47 [+35.26, +39.66] |
| Δ_insufficient | +36.98 [+34.81, +39.15] |
| Δ_contradicted | +0.49 [+0.29, +0.70] |

Direction: supports the predicted direction (theta_1 > 0). Magnitude vs +10 pp: entirely above +10 pp.

### 3×3 transition table (rows SYL, columns FULL; θ₁ weights)

| SYL \ FULL | supported | insufficient_evidence | contradicted |
|---|---|---|---|
| supported | 0.5761 | 0.0129 | 0.0007 |
| insufficient_evidence | 0.3828 | 0.0159 | 0.0025 |
| contradicted | 0.0054 | 0.0026 | 0.0012 |

### Contribution to θ₁ by summary section

| Section | Contribution (pp) |
|---|---|
| Case | +0.64 [+0.38, +0.90] |
| Factual Background | +9.75 [+8.68, +10.83] |
| Holding and Disposition | +1.29 [+0.88, +1.74] |
| Procedural History | +6.58 [+5.67, +7.56] |
| Question Presented | +0.82 [+0.61, +1.04] |
| Reasoning of the Court | +7.85 [+6.66, +9.13] |
| Separate Opinions | +10.54 [+8.64, +12.34] |

### Contribution to θ₁ by attribution type

| Attribution | Contribution (pp) |
|---|---|
| case_fact | +9.35 [+8.28, +10.46] |
| concurrence | +6.51 [+4.87, +8.22] |
| dissent | +4.43 [+2.92, +5.92] |
| majority_holding | +1.24 [+0.84, +1.69] |
| majority_reasoning | +7.79 [+6.64, +9.02] |
| other | +0.89 [+0.58, +1.21] |
| procedural_history | +7.25 [+6.25, +8.34] |

### θ₁ by stratum (exploratory)

| Group | θ₁ |
|---|---|
| famous_pre | +40.29 [+36.30, +44.03] |
| obscure_pre | +39.06 [+35.30, +42.70] |
| recent | +33.05 [+29.14, +36.94] |

### θ₁ by generator (exploratory)

| Group | θ₁ |
|---|---|
| haiku55 | +39.64 [+37.07, +42.19] |
| luna6 | +31.29 [+28.77, +33.82] |
| opus55 | +42.81 [+40.20, +45.45] |
| sol62 | +36.04 [+33.48, +38.64] |

### θ₁ by judge (exploratory)

| Group | θ₁ |
|---|---|
| sonnet55 | +36.81 [+34.43, +39.12] |
| terra61 | +38.13 [+35.97, +40.33] |

### θ₁ by exposure tier (exploratory)

| Group | θ₁ |
|---|---|
| possibly_seen | +37.47 [+35.26, +39.66] |

## E2 document adherence (exploratory (fewer than 36 eligible cases or fewer than 10 in a stratum))

| Quantity | Estimate [97.5% CI] |
|---|---|
| θ₂ = acc(B) − acc(C) | +0.00 [+0.00, +0.00] (degenerate) |
| acc(B) | +100.00 [+100.00, +100.00] (degenerate) |
| acc(C) | +100.00 [+100.00, +100.00] (degenerate) |

- R = P(C = old): 0.000 [0.000, 0.000] (degenerate); 28 trials, 7 distinct cases
- R | A = old: 0.000 [0.000, 0.000] (degenerate); 15 trials, 6 distinct cases

Decision: degenerate interval (flagged); direction not assessed. Eligible cases: 7.

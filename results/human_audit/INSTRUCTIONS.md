# Human audit (Gate G7)

120 claims, sampled by case stratum x pattern class (8 per cell, small cells whole,
remainder reallocated proportionally). Estimates use Hajek weights from the inclusion
probabilities in the key file, which must stay closed until every pass is locked.

1. **Pass 1 (syllabus).** Label every row of `pass1_syllabus.csv` against
   `evidence/<case>__syllabus.txt` only. Do not open the full opinion. When done, lock the
   file (make it read-only, record its SHA256).
2. **Pass 2 (full opinion).** Label `pass2_full_opinion.csv` (reshuffled order) against
   `evidence/<case>__full_opinion.txt`. Complete it on the next day, separately from pass 1.
3. **Pass 3 (intra-rater repeat).** At least 48 hours after pass 1, relabel the
   30 claims in `pass3_intra_rater_repeat_*.csv`, without looking at earlier labels.

Labels: `supported`, `contradicted` or `insufficient_evidence`, with the same definitions as
the judges. You are blind to all judge verdicts; audit IDs are assigned in random order and
carry no information about how a claim was sampled. `qualitative_candidates.csv` lists
judge-judge disagreements (none of them in the audit sample) for a separate qualitative read;
they are excluded from every estimate.

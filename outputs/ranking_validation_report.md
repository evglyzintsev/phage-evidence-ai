# Ranking Validation Report

## Ranking Method

- Primary: hard safety tier and genomic safety score.
- Secondary: therapeutic-readiness status and literature confidence.
- Hard penalty: safety red flags and temperate-phage risk.
- Important rule: literature confidence cannot rescue a phage with hard genomic safety red flags.
- Important rule: candidates with the same hard safety tier and genomic safety should be treated as soft ties unless strong sample-specific evidence separates them.

## Overall Interpretation

Ranking reliability: **soft_tie** — The top candidates share the same hard safety tier and genomic safety score.

T3 and T7 are in the same hard safety tier and have the same genomic safety score. T3 is listed first only because of secondary tie-breakers such as literature confidence or therapeutic-readiness status. This should be interpreted as a provisional ordering, not a strong biological difference.

Hard-penalized phages: P22. These are ranked lower because safety/temperate-phage markers were detected, not necessarily because their assemblies are low quality.

## Ranked Phages

| Rank | Phage | Safety tier | Genomic safety | Score reliability | Literature consistency | Pipeline conf. | Literature conf. | Therapeutic status | Hard flags | Reason |
|---:|---|---:|---:|---|---|---:|---:|---|---:|---|
| 1 | T3 | 3 | 1.0 | internally_verified | supported | 0.61 | 0.6 | partially_supported | 0 | promising_but_requires_manual_review |
| 2 | T7 | 3 | 1.0 | internally_verified | partially_supported | 0.61 | 0.4 | insufficient_evidence | 0 | genomically_promising_but_weak_literature_support |
| 3 | P22 | 0 | 0.45 | internally_verified | supported | 0.77 | 0.6 | contradicted_or_manual_review | 1 | lower_rank_due_to_hard_safety_red_flags |

## Interpretation Warnings

- **T7** — high_genomic_safety_low_literature_confidence: This phage has high genomic safety but weak/no literature support in the current audit. Classify as promising but under-validated, not fully validated.
- **P22** — evidence_supports_risk_not_priority: High pipeline confidence may mean the risky features are confidently detected, not that the phage is a better therapeutic candidate.
- **T3 / T7** — soft_tie_between_candidates: T3 and T7 have the same hard safety tier and genomic safety score. Their order should be treated as a soft tie-break, not a strong biological ranking.

## Pairwise Comparisons

- **T3 vs T7**: soft_tie_break_by_literature_confidence. T3 and T7 are in the same hard safety tier and have the same genomic safety score. T3 is placed higher only as a soft tie-break because it has stronger literature confidence (0.6 vs 0.4). This is not a strong biological ranking unless the literature is sample-specific and relevant. Reliability: **soft_tie** — Same hard safety tier and same genomic safety score.
- **T3 vs P22**: ranking_supported_by_hard_safety_tier. T3 ranks above P22 because T3 has no hard safety red flags, while P22 is hard-penalized by detected safety/temperate-phage markers. Reliability: **strongly_supported** — Different hard safety tiers.
- **T7 vs P22**: ranking_supported_by_hard_safety_tier. T7 ranks above P22 because T7 has no hard safety red flags, while P22 is hard-penalized by detected safety/temperate-phage markers. Reliability: **strongly_supported** — Different hard safety tiers.

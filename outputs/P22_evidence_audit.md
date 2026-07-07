# Evidence Audit: P22

## Summary

P22 has a low_genomic_safety classification and is assigned 'temperate_risk_manual_review'. The reported genomic score is 0.44999999999999996 and the score arithmetic is verified. Literature consistency is supported. Key point: temperate-phage markers were detected; no AMR/virulence markers were detected by the pipeline; 20 paper/abstract-based evidence reference(s) were linked to claim interpretation. The reported genomic safety score reflects penalties from detected risk markers: integrase (-0.30); lysogeny (-0.25). It is not ranked low because the assembly is poor; it is ranked low because the genome contains temperate/lysogeny-associated markers.

## Validation Profile

- **Priority class:** temperate_risk_manual_review
- **Genomic safety:** low_genomic_safety
- **Pipeline confidence:** high (0.77)
- **Literature confidence:** medium (0.6)
- **Therapeutic readiness:** contradicted_or_manual_review (0.0)
- **Combined evidence confidence:** medium (0.45)

## Score Reliability

- **Reported genomic score:** 0.44999999999999996
- **Recomputed genomic score:** 0.45
- **Arithmetic status:** verified
- **Pipeline input status:** supported_by_pipeline
- **Literature consistency:** supported
- **Interpretation:** The reported genomic safety score reflects penalties from detected risk markers: integrase (-0.30); lysogeny (-0.25).

## Evidence Loaded

- Full-text PDFs loaded: 7
- Retrieved full-text TXT/XML files loaded: 29
- Manual text files loaded: 0
- Total full-text sources loaded: 36
- Abstract/text files loaded: 100
- Manual evidence sources from papers/: 7
- Sample-specific abstracts: 93
- Shared/general abstracts: 7
- Paper-based claim references used: 20

## Evidence Reliability Warnings

- Some direct-looking records were reclassified at claim-support level and not used as direct support.
- Evidence quality counts: direct=18, related=2, general=0, weak=0, rejected=0.

### Claim-routing warnings

- AMR/virulence or therapeutic evidence contained transduction-risk context; it was routed as cautionary risk context, not AMR/virulence absence or therapeutic-readiness support.

## Evidence Routing Warnings

### LLM fallback events

- LLM judge fell back to deterministic routing for 20 item(s); full exception details are stored in backend JSON.
- Affected sources: 030_Corrected_sequence_of_the_bacteriophage_p22_genome..txt | chunk 0, 001_Mud-P22..txt | chunk 0, 002_Working_with_Phage_P22..txt | chunk 0, 006_Bacteriophage_P22_SieA_mediated_superinfection_exclusion..txt | chunk 0, 023_Ant-mediated_transactivation_of_early_genes_in_Salmonella_prophage_P22_by..., 006_Bacteriophage_P22_SieA_mediated_superinfection_exclusion._NCBI_EFetch_PMC....

## Internal Warnings

- **temperate_phage_risk** (high): Integrase or lysogeny markers were detected. Natural therapeutic use should require strong manual review or exclusion.

## Claim Results

| Claim | Verdict | Paper-vs-JSON | Confidence | Manual review | Reason |
|---|---|---|---|---|---|
| P22_GENOME_QUALITY | SUPPORTED | partially_supports (partially_supports_score_claim:3) | high | False | Genome-quality metrics support a complete, low-contamination assembly. |
| P22_LYSOGENY_MARKERS | SUPPORTED | supports (supports_risk_penalty:2) | high | True | Lifestyle-risk marker detection is supported by the pipeline and justifies manual review. |
| P22_AMR_VIRULENCE | PIPELINE_SUPPORTED_ONLY | does_not_address (supports_context_only:4) | medium | True | No AMR/virulence markers were detected by the pipeline, but this depends on database coverage and thresholds. |
| P22_ANNOTATION_COMPLETENESS | PARTIALLY_SUPPORTED | partially_supports (partially_supports_score_claim:3) | medium | True | Annotation completeness is reasonable but still needs manual/database review. |
| P22_CORE_PROTEINS | PARTIALLY_SUPPORTED | partially_supports (partially_supports_score_claim:3) | medium | True | Core proteins are detected, supporting biological consistency, but reference comparison is still needed. |
| P22_HOST_EVIDENCE | DATA_GAP_CONFIRMED | partially_supports (partially_supports_score_claim:1) | high | True | The report confirms that host-range evidence is missing. |
| P22_THERAPEUTIC_READINESS | CONTRADICTED | supports (supports_risk_penalty:4) | high | True | Therapeutic readiness is contradicted/manual-review because genomic risk markers were detected. |

## Paper Evidence References

- **P22_GENOME_QUALITY** — evidence_quality=direct_sample — claim_support_quality=partial_support —  — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific genome context is present, but the paper does not directly provide the score.json quality metrics. — abstract_or_metadata_text — 030_Corrected_sequence_of_the_bacteriophage_p22_genome..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Corrected sequence of the bacteriophage p22 genome. Journal: Journal of bacteriology Year: 2003 DOI: 10.1128/JB.185.4.1475-1477.2003 PMID: 12562822 PMCID: PMC169... Reasons: Sample-specific genome context is present, but the paper does not directly provide the score.json quality metrics..
- **P22_GENOME_QUALITY** — evidence_quality=direct_sample — claim_support_quality=partial_support —  — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific genome context is present, but the paper does not directly provide the score.json quality metrics. — abstract_or_metadata_text — 001_Mud-P22..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Mud-P22. Journal: Methods in enzymology Year: 2007 DOI: 10.1016/S0076-6879(06)21019-X PMID: 17352927 PMCID: None Source: PubMed Query label: P22 fielded: P22 Que... Reasons: Sample-specific genome context is present, but the paper does not directly provide the score.json quality metrics..
- **P22_GENOME_QUALITY** — evidence_quality=direct_sample — claim_support_quality=partial_support —  — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific genome context is present, but the paper does not directly provide the score.json quality metrics. — abstract_or_metadata_text — 002_Working_with_Phage_P22..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Working with Phage P22. Journal: Cold Spring Harbor protocols Year: 2022 DOI: 10.1101/pdb.prot107850 PMID: 35960630 PMCID: None Source: PubMed Query label: P22 f... Reasons: Sample-specific genome context is present, but the paper does not directly provide the score.json quality metrics..
- **P22_LYSOGENY_MARKERS** — evidence_quality=direct_sample — claim_support_quality=direct_support —  — paper_json_route=supports_risk_penalty — llm_judge_used=false — Route reason: Direct sample-specific lifestyle/transduction evidence supports the pipeline risk penalty. — abstract_or_metadata_text — 006_Bacteriophage_P22_SieA_mediated_superinfection_exclusion..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Bacteriophage P22 SieA mediated superinfection exclusion. Journal: bioRxiv : the preprint server for biology Year: 2023 DOI: 10.1101/2023.08.15.553423 PMID: 3764... Reasons: Direct sample-specific lifestyle/transduction evidence supports the pipeline risk penalty..
- **P22_LYSOGENY_MARKERS** — evidence_quality=direct_sample — claim_support_quality=direct_support —  — paper_json_route=supports_risk_penalty — llm_judge_used=false — Route reason: Direct sample-specific lifestyle/transduction evidence supports the pipeline risk penalty. — abstract_or_metadata_text — 023_Ant-mediated_transactivation_of_early_genes_in_Salmonella_prophage_P22_by_superinfecting_virulent_P22_mutants..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Ant-mediated transactivation of early genes in Salmonella prophage P22 by superinfecting virulent P22 mutants. Journal: Molecular & general genetics : MGG Year: ... Reasons: Direct sample-specific lifestyle/transduction evidence supports the pipeline risk penalty..
- **P22_AMR_VIRULENCE** — evidence_quality=direct_sample — claim_support_quality=risk_context —  — paper_json_route=supports_context_only — llm_judge_used=false — Route reason: Transduction/gene-transfer risk context does not validate AMR/virulence gene absence. — retrieved_full_text — 006_Bacteriophage_P22_SieA_mediated_superinfection_exclusion._NCBI_EFetch_PMC_XML.txt | chunk 8: induction from within the swine gastrointestinal tract and in manure. Prophage induction can be stimulated by various environmental signals and stresses including ultraviolet light, hydrogen peroxide, mitomycin C, and... Reasons: Transduction/gene-transfer risk context does not validate AMR/virulence gene absence..
- **P22_AMR_VIRULENCE** — evidence_quality=direct_sample — claim_support_quality=risk_context —  — paper_json_route=supports_context_only — llm_judge_used=false — Route reason: Transduction/gene-transfer risk context does not validate AMR/virulence gene absence. — retrieved_full_text — 006_Bacteriophage_P22_SieA_mediated_superinfection_exclusion._NCBI_EFetch_PMC_XML.txt | chunk 5: the gene knockout with the neo marker was moved to another strain background by transduction using a P22 phage with a high transduction frequency. Flp mediated deletion of the neo or cat gene was performed by transfer... Reasons: Transduction/gene-transfer risk context does not validate AMR/virulence gene absence..
- **P22_AMR_VIRULENCE** — evidence_quality=related_context — claim_support_quality=risk_context —  — paper_json_route=supports_context_only — llm_judge_used=false — Route reason: Transduction/gene-transfer risk context does not validate AMR/virulence gene absence. — retrieved_full_text — 006_Bacteriophage_P22_SieA_mediated_superinfection_exclusion._NCBI_EFetch_PMC_XML.txt | chunk 12: have shown are capable of generalized transduction, suggesting that these multidrug-resistant isolates contain a P22-like prophage. To confirm that a phage capable of generalized transduction is required for carbadox-... Reasons: paper discusses similarity/relationship to the target phage; Transduction/gene-transfer risk context does not validate AMR/virulence gene absence..
- **P22_AMR_VIRULENCE** — evidence_quality=related_context — claim_support_quality=risk_context —  — paper_json_route=supports_context_only — llm_judge_used=false — Route reason: Transduction/gene-transfer risk context does not validate AMR/virulence gene absence. — retrieved_full_text — 006_Bacteriophage_P22_SieA_mediated_superinfection_exclusion._NCBI_EFetch_PMC_XML.txt | chunk 2: of the current study was to evaluate prophage induction and genetic transfer in S . Typhimurium following carbadox exposure. Our research demonstrates that carbadox induced prophage production, thereby generating infe... Reasons: paper discusses similarity/relationship to the target phage; Transduction/gene-transfer risk context does not validate AMR/virulence gene absence..
- **P22_ANNOTATION_COMPLETENESS** — evidence_quality=direct_sample — claim_support_quality=partial_support —  — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific genome context is present, but direct annotation-completeness evidence was not identified. — abstract_or_metadata_text — 030_Corrected_sequence_of_the_bacteriophage_p22_genome..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Corrected sequence of the bacteriophage p22 genome. Journal: Journal of bacteriology Year: 2003 DOI: 10.1128/JB.185.4.1475-1477.2003 PMID: 12562822 PMCID: PMC169... Reasons: Sample-specific genome context is present, but direct annotation-completeness evidence was not identified..
- **P22_ANNOTATION_COMPLETENESS** — evidence_quality=direct_sample — claim_support_quality=partial_support —  — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific genome context is present, but direct annotation-completeness evidence was not identified. — abstract_or_metadata_text — 001_Mud-P22..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Mud-P22. Journal: Methods in enzymology Year: 2007 DOI: 10.1016/S0076-6879(06)21019-X PMID: 17352927 PMCID: None Source: PubMed Query label: P22 fielded: P22 Que... Reasons: Sample-specific genome context is present, but direct annotation-completeness evidence was not identified..
- **P22_ANNOTATION_COMPLETENESS** — evidence_quality=direct_sample — claim_support_quality=partial_support —  — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific genome context is present, but direct annotation-completeness evidence was not identified. — abstract_or_metadata_text — 002_Working_with_Phage_P22..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Working with Phage P22. Journal: Cold Spring Harbor protocols Year: 2022 DOI: 10.1101/pdb.prot107850 PMID: 35960630 PMCID: None Source: PubMed Query label: P22 f... Reasons: Sample-specific genome context is present, but direct annotation-completeness evidence was not identified..
- **P22_CORE_PROTEINS** — evidence_quality=direct_sample — claim_support_quality=partial_support —  — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific phage-biology context is present, but expected core proteins/genes are not explicit. — abstract_or_metadata_text — 030_Corrected_sequence_of_the_bacteriophage_p22_genome..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Corrected sequence of the bacteriophage p22 genome. Journal: Journal of bacteriology Year: 2003 DOI: 10.1128/JB.185.4.1475-1477.2003 PMID: 12562822 PMCID: PMC169... Reasons: Sample-specific phage-biology context is present, but expected core proteins/genes are not explicit..
- **P22_CORE_PROTEINS** — evidence_quality=direct_sample — claim_support_quality=partial_support —  — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific phage-biology context is present, but expected core proteins/genes are not explicit. — abstract_or_metadata_text — 001_Mud-P22..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Mud-P22. Journal: Methods in enzymology Year: 2007 DOI: 10.1016/S0076-6879(06)21019-X PMID: 17352927 PMCID: None Source: PubMed Query label: P22 fielded: P22 Que... Reasons: Sample-specific phage-biology context is present, but expected core proteins/genes are not explicit..
- **P22_CORE_PROTEINS** — evidence_quality=direct_sample — claim_support_quality=partial_support —  — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific phage-biology context is present, but expected core proteins/genes are not explicit. — abstract_or_metadata_text — 002_Working_with_Phage_P22..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Working with Phage P22. Journal: Cold Spring Harbor protocols Year: 2022 DOI: 10.1101/pdb.prot107850 PMID: 35960630 PMCID: None Source: PubMed Query label: P22 f... Reasons: Sample-specific phage-biology context is present, but expected core proteins/genes are not explicit..
- **P22_HOST_EVIDENCE** — evidence_quality=direct_sample — claim_support_quality=partial_support —  — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Paper gives host-range or infection context, but score.json host_evidence_score remains missing until structured host metadata is extracted. — abstract_or_metadata_text — 069_Transduction_by_bacteriophage_P22_in_nonsmooth_mutants_of_Salmonella_typhimurium..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Transduction by bacteriophage P22 in nonsmooth mutants of Salmonella typhimurium. Journal: Journal of bacteriology Year: 1967 DOI: 10.1128/jb.93.5.1588-1597.1967... Reasons: Paper gives host-range or infection context, but score.json host_evidence_score remains missing until structured host metadata is extracted..
- **P22_THERAPEUTIC_READINESS** — evidence_quality=direct_sample — claim_support_quality=risk_context —  — paper_json_route=supports_risk_penalty — llm_judge_used=false — Route reason: Risk evidence informs caution but does not support therapeutic readiness. — abstract_or_metadata_text — 006_Bacteriophage_P22_SieA_mediated_superinfection_exclusion..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Bacteriophage P22 SieA mediated superinfection exclusion. Journal: bioRxiv : the preprint server for biology Year: 2023 DOI: 10.1101/2023.08.15.553423 PMID: 3764... Reasons: Risk evidence informs caution but does not support therapeutic readiness..
- **P22_THERAPEUTIC_READINESS** — evidence_quality=direct_sample — claim_support_quality=risk_context —  — paper_json_route=supports_risk_penalty — llm_judge_used=false — Route reason: Risk evidence informs caution but does not support therapeutic readiness. — abstract_or_metadata_text — 023_Ant-mediated_transactivation_of_early_genes_in_Salmonella_prophage_P22_by_superinfecting_virulent_P22_mutants..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Ant-mediated transactivation of early genes in Salmonella prophage P22 by superinfecting virulent P22 mutants. Journal: Molecular & general genetics : MGG Year: ... Reasons: Risk evidence informs caution but does not support therapeutic readiness..
- **P22_THERAPEUTIC_READINESS** — evidence_quality=direct_sample — claim_support_quality=risk_context —  — paper_json_route=supports_risk_penalty — llm_judge_used=false — Route reason: Risk evidence informs caution but does not support therapeutic readiness. — abstract_or_metadata_text — 050_Dual_control_of_lysogeny_by_bacteriophage_P22_an_antirepressor_locus_and_its_controlling_elements..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Dual control of lysogeny by bacteriophage P22: an antirepressor locus and its controlling elements. Journal: Journal of molecular biology Year: 1975 DOI: 10.1016... Reasons: Risk evidence informs caution but does not support therapeutic readiness..
- **P22_THERAPEUTIC_READINESS** — evidence_quality=direct_sample — claim_support_quality=risk_context —  — paper_json_route=supports_risk_penalty — llm_judge_used=false — Route reason: Risk evidence informs caution but does not support therapeutic readiness. — abstract_or_metadata_text — 074_Bacteriophage_P22_tail_protein_gene_expression..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Bacteriophage P22 tail protein gene expression. Journal: Journal of virology Year: 1985 DOI: 10.1128/JVI.53.1.180-184.1985 PMID: 3155554 PMCID: PMC255003 Source:... Reasons: Risk evidence informs caution but does not support therapeutic readiness..

## Evidence Quality Breakdown

### Direct sample-specific evidence

- **P22_GENOME_QUALITY** — claim_support_quality=partial_support — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific genome context is present, but the paper does not directly provide the score.json quality metrics. — abstract_or_metadata_text — 030_Corrected_sequence_of_the_bacteriophage_p22_genome..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Corrected sequence of the bacteriophage p22 genome. Journal: Journal of bacteriology Year: 2003 DOI: 10.1128/JB.185.4.1475-1477.2003 PMID: 12562822 PMCID: PMC169... Reason: Sample-specific genome context is present, but the paper does not directly provide the score.json quality metrics..
- **P22_GENOME_QUALITY** — claim_support_quality=partial_support — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific genome context is present, but the paper does not directly provide the score.json quality metrics. — abstract_or_metadata_text — 001_Mud-P22..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Mud-P22. Journal: Methods in enzymology Year: 2007 DOI: 10.1016/S0076-6879(06)21019-X PMID: 17352927 PMCID: None Source: PubMed Query label: P22 fielded: P22 Que... Reason: Sample-specific genome context is present, but the paper does not directly provide the score.json quality metrics..
- **P22_GENOME_QUALITY** — claim_support_quality=partial_support — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific genome context is present, but the paper does not directly provide the score.json quality metrics. — abstract_or_metadata_text — 002_Working_with_Phage_P22..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Working with Phage P22. Journal: Cold Spring Harbor protocols Year: 2022 DOI: 10.1101/pdb.prot107850 PMID: 35960630 PMCID: None Source: PubMed Query label: P22 f... Reason: Sample-specific genome context is present, but the paper does not directly provide the score.json quality metrics..
- **P22_LYSOGENY_MARKERS** — claim_support_quality=direct_support — paper_json_route=supports_risk_penalty — llm_judge_used=false — Route reason: Direct sample-specific lifestyle/transduction evidence supports the pipeline risk penalty. — abstract_or_metadata_text — 006_Bacteriophage_P22_SieA_mediated_superinfection_exclusion..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Bacteriophage P22 SieA mediated superinfection exclusion. Journal: bioRxiv : the preprint server for biology Year: 2023 DOI: 10.1101/2023.08.15.553423 PMID: 3764... Reason: Direct sample-specific lifestyle/transduction evidence supports the pipeline risk penalty..
- **P22_LYSOGENY_MARKERS** — claim_support_quality=direct_support — paper_json_route=supports_risk_penalty — llm_judge_used=false — Route reason: Direct sample-specific lifestyle/transduction evidence supports the pipeline risk penalty. — abstract_or_metadata_text — 023_Ant-mediated_transactivation_of_early_genes_in_Salmonella_prophage_P22_by_superinfecting_virulent_P22_mutants..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Ant-mediated transactivation of early genes in Salmonella prophage P22 by superinfecting virulent P22 mutants. Journal: Molecular & general genetics : MGG Year: ... Reason: Direct sample-specific lifestyle/transduction evidence supports the pipeline risk penalty..
- **P22_AMR_VIRULENCE** — claim_support_quality=risk_context — paper_json_route=supports_context_only — llm_judge_used=false — Route reason: Transduction/gene-transfer risk context does not validate AMR/virulence gene absence. — retrieved_full_text — 006_Bacteriophage_P22_SieA_mediated_superinfection_exclusion._NCBI_EFetch_PMC_XML.txt | chunk 8: induction from within the swine gastrointestinal tract and in manure. Prophage induction can be stimulated by various environmental signals and stresses including ultraviolet light, hydrogen peroxide, mitomycin C, and... Reason: Transduction/gene-transfer risk context does not validate AMR/virulence gene absence..
- **P22_AMR_VIRULENCE** — claim_support_quality=risk_context — paper_json_route=supports_context_only — llm_judge_used=false — Route reason: Transduction/gene-transfer risk context does not validate AMR/virulence gene absence. — retrieved_full_text — 006_Bacteriophage_P22_SieA_mediated_superinfection_exclusion._NCBI_EFetch_PMC_XML.txt | chunk 5: the gene knockout with the neo marker was moved to another strain background by transduction using a P22 phage with a high transduction frequency. Flp mediated deletion of the neo or cat gene was performed by transfer... Reason: Transduction/gene-transfer risk context does not validate AMR/virulence gene absence..
- **P22_ANNOTATION_COMPLETENESS** — claim_support_quality=partial_support — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific genome context is present, but direct annotation-completeness evidence was not identified. — abstract_or_metadata_text — 030_Corrected_sequence_of_the_bacteriophage_p22_genome..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Corrected sequence of the bacteriophage p22 genome. Journal: Journal of bacteriology Year: 2003 DOI: 10.1128/JB.185.4.1475-1477.2003 PMID: 12562822 PMCID: PMC169... Reason: Sample-specific genome context is present, but direct annotation-completeness evidence was not identified..
- **P22_ANNOTATION_COMPLETENESS** — claim_support_quality=partial_support — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific genome context is present, but direct annotation-completeness evidence was not identified. — abstract_or_metadata_text — 001_Mud-P22..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Mud-P22. Journal: Methods in enzymology Year: 2007 DOI: 10.1016/S0076-6879(06)21019-X PMID: 17352927 PMCID: None Source: PubMed Query label: P22 fielded: P22 Que... Reason: Sample-specific genome context is present, but direct annotation-completeness evidence was not identified..
- **P22_ANNOTATION_COMPLETENESS** — claim_support_quality=partial_support — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific genome context is present, but direct annotation-completeness evidence was not identified. — abstract_or_metadata_text — 002_Working_with_Phage_P22..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Working with Phage P22. Journal: Cold Spring Harbor protocols Year: 2022 DOI: 10.1101/pdb.prot107850 PMID: 35960630 PMCID: None Source: PubMed Query label: P22 f... Reason: Sample-specific genome context is present, but direct annotation-completeness evidence was not identified..
- **P22_CORE_PROTEINS** — claim_support_quality=partial_support — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific phage-biology context is present, but expected core proteins/genes are not explicit. — abstract_or_metadata_text — 030_Corrected_sequence_of_the_bacteriophage_p22_genome..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Corrected sequence of the bacteriophage p22 genome. Journal: Journal of bacteriology Year: 2003 DOI: 10.1128/JB.185.4.1475-1477.2003 PMID: 12562822 PMCID: PMC169... Reason: Sample-specific phage-biology context is present, but expected core proteins/genes are not explicit..
- **P22_CORE_PROTEINS** — claim_support_quality=partial_support — paper_json_route=partially_supports_score_claim — llm_judge_used=false — Route reason: Sample-specific phage-biology context is present, but expected core proteins/genes are not explicit. — abstract_or_metadata_text — 001_Mud-P22..txt | chunk 0: Evidence scope: sample_specific Database: PubMed Title: Mud-P22. Journal: Methods in enzymology Year: 2007 DOI: 10.1016/S0076-6879(06)21019-X PMID: 17352927 PMCID: None Source: PubMed Query label: P22 fielded: P22 Que... Reason: Sample-specific phage-biology context is present, but expected core proteins/genes are not explicit..
- ... 6 more omitted from Markdown.

### Related/contextual evidence

- **P22_AMR_VIRULENCE** — claim_support_quality=risk_context — paper_json_route=supports_context_only — llm_judge_used=false — Route reason: Transduction/gene-transfer risk context does not validate AMR/virulence gene absence. — retrieved_full_text — 006_Bacteriophage_P22_SieA_mediated_superinfection_exclusion._NCBI_EFetch_PMC_XML.txt | chunk 12: have shown are capable of generalized transduction, suggesting that these multidrug-resistant isolates contain a P22-like prophage. To confirm that a phage capable of generalized transduction is required for carbadox-... Reason: paper discusses similarity/relationship to the target phage; Transduction/gene-transfer risk context does not validate AMR/virulence gene absence..
- **P22_AMR_VIRULENCE** — claim_support_quality=risk_context — paper_json_route=supports_context_only — llm_judge_used=false — Route reason: Transduction/gene-transfer risk context does not validate AMR/virulence gene absence. — retrieved_full_text — 006_Bacteriophage_P22_SieA_mediated_superinfection_exclusion._NCBI_EFetch_PMC_XML.txt | chunk 2: of the current study was to evaluate prophage induction and genetic transfer in S . Typhimurium following carbadox exposure. Our research demonstrates that carbadox induced prophage production, thereby generating infe... Reason: paper discusses similarity/relationship to the target phage; Transduction/gene-transfer risk context does not validate AMR/virulence gene absence..

### General background evidence

- None.

### Rejected or downgraded evidence

- None.

### Rejected as not relevant

- None.

### Claim-support rejected/downgraded evidence

- None.


## Pipeline Evidence References

- **P22_GENOME_QUALITY** — score.json: n_contigs=1, completeness=100.0%, contamination=0.0%.
- **P22_LYSOGENY_MARKERS** — score.json: Reported lifestyle-marker values: {'integrase': True, 'lysogeny': True, 'recombinase': False, 'transposase': False}
- **P22_AMR_VIRULENCE** — score.json: Reported AMR/virulence values: {'amr': False, 'virulence': False, 'anti_crispr': False, 'defense': False}
- **P22_ANNOTATION_COMPLETENESS** — score.json: Hypothetical protein percentage: 32.3; core proteins: {'terminase': True, 'portal': True, 'capsid_head': True, 'tail': True, 'lysis': True}
- **P22_CORE_PROTEINS** — score.json: Reported core-protein detections: {'terminase': True, 'portal': True, 'capsid_head': True, 'tail': True, 'lysis': True}
- **P22_HOST_EVIDENCE** — score.json: host_evidence_score is null/missing.
- **P22_THERAPEUTIC_READINESS** — score.json: Therapeutic readiness is contradicted by detected safety red flags or temperate-phage markers.

## Missing Evidence / Cautions

### P22_LYSOGENY_MARKERS

- Caution: This supports manual review or exclusion for natural therapeutic use; it does not imply poor assembly quality.

### P22_AMR_VIRULENCE

- Missing: AMR/virulence database names
- Missing: database versions
- Missing: search thresholds
- Missing: manual review of borderline or hypothetical hits
- Caution: Related risk context: transduction/gene-transfer evidence may increase caution, but it does not validate AMR/virulence gene absence.

### P22_ANNOTATION_COMPLETENESS

- Missing: function-level review of hypothetical proteins
- Missing: database versions and search thresholds

### P22_CORE_PROTEINS

- Missing: function-level validation of core protein annotations
- Missing: reference-genome comparison
- Caution: Integrase/lysogeny markers affect therapeutic suitability, not the presence of core structural genes.

### P22_HOST_EVIDENCE

- Missing: host metadata
- Missing: strain-level host-range data
- Missing: phenotypic killing assays
- Caution: Host evidence in papers does not automatically fill score.json host_evidence_score; target-strain applicability still needs extraction.

### P22_THERAPEUTIC_READINESS

- Missing: manual review of temperate-phage markers
- Missing: evidence of genetic engineering/removal of lysogeny functions if therapeutic use is considered
- Missing: host-range evidence
- Missing: phenotypic killing assays
- Missing: transduction-risk assessment
- Missing: production/purity evidence


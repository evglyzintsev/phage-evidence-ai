
# Evidence Pipeline Quick Commands

## 1. Fetch papers for one phage

Use this first when you need to collect papers/abstracts/full texts for a score report.

```bash
.venv/bin/python scripts/fetch_papers.py reports/P22_score.json \
  --max-results 5 \
  --top-missing 5
```

Meaning:

```text
--max-results 5   = inspect up to 5 PubMed/Europe PMC results per query
--top-missing 5   = keep top 5 PDF-required / missing-full-text papers for manual review
```

For all score reports:

```bash
.venv/bin/python scripts/fetch_papers.py --all-reports --workers 3
```

---

## 2. Run a normal audit

Use this after evidence has already been fetched.

```bash
.venv/bin/python scripts/evidence_audit.py reports/P22_score.json
```

This is the default deterministic audit. It compares the score report against local evidence and writes:

```text
outputs/P22_evidence_audit_backend.json
outputs/P22_evidence_audit.md
outputs/P22_short_description.txt
outputs/P22_missing_evidence_requests.json
```

---

## 3. Rebuild cache only when needed

Use `--rebuild-cache` only if papers, abstracts, full texts, or parsing logic changed.

```bash
.venv/bin/python scripts/evidence_audit.py reports/P22_score.json --rebuild-cache
```

If the papers/abstracts/full texts have not changed, do **not** rebuild cache.

---

## 4. RAG / chunk-based retrieval audit

Use this when you want the audit to retrieve the most relevant evidence chunks using embeddings.

```bash
.venv/bin/python scripts/evidence_audit.py reports/P22_score.json \
  --use-rag \
  --top-k 3
```

`--top-k` controls how many evidence chunks are retrieved.

```text
--top-k 2 = faster, cheaper, less text, but possibly weaker evidence coverage
--top-k 3 = balanced default
--top-k 4 or 6 = more chunks, more context, slower
```

If evidence changed and you want fresh chunk/embedding cache:

```bash
.venv/bin/python scripts/evidence_audit.py reports/P22_score.json \
  --use-rag \
  --top-k 3 \
  --rebuild-cache
```

---

## 5. Slower final audit with local LLM judge

Normal audit first, LLM judge only for final review. Otherwise you’ll waste time and maybe confuse deterministic score reliability with model-based literature interpretation.
Use this only for slower final evidence retrieval/reasoning, when you want the model to judge paper-vs-score consistency from actual literature text.


```bash
.venv/bin/python scripts/evidence_audit.py reports/T7_score.json \
  --use-llm-judge \
  --llm-judge-model qwen3:8b
```

Requirements:

```text
Ollama must be running.
The model qwen3:8b must be installed.
If the model fails, the audit falls back to deterministic routing and records the fallback.
```

Default judge model is:

```text
llama3.1:8b
```

---

## 6. Auto-only audit

Use this when you want to ignore manual papers in `papers/` and audit only automatically fetched evidence.

```bash
.venv/bin/python scripts/evidence_audit.py reports/P22_score.json \
  --ignore-manual-papers
```

Important:

```text
There is no real --auto-only flag.
Use --ignore-manual-papers instead.
```

---

## 7. Deep iterative audit

Use this when missing or weak evidence should trigger targeted follow-up searches.

```bash
.venv/bin/python scripts/run_iterative_audit.py reports/P22_score.json \
  --max-iterations 2
```

Use `--refetch` if the existing broad evidence archive is stale:

```bash
.venv/bin/python scripts/run_iterative_audit.py reports/P22_score.json \
  --refetch \
  --max-iterations 2
```

With local LLM judge:

```bash
.venv/bin/python scripts/run_iterative_audit.py reports/P22_score.json \
  --max-iterations 2 \
  --use-llm-judge \
  --llm-judge-model qwen3:8b

  (default is llama3.1:8b)
```

---

## 8. Compare/rank phages

Run this after at least two per-sample audits exist.

```bash
.venv/bin/python scripts/compare_scores.py --auto-only-aware
```

This reads existing audit backend JSON files and writes:

```text
outputs/ranking_validation_report.json
outputs/ranking_validation_report.md
```

Interpretation rules:

```text
Hard safety flags cannot be rescued by literature confidence.
Same-tier / same-genomic-score phages should be treated as soft ties unless strong direct evidence separates them.
Unresolved therapeutic evidence gaps prevent strong therapeutic ordering.
```

---

## 9. All-in-one pipeline

Use this for the full workflow:

```bash
.venv/bin/python scripts/run_evidence_pipeline.py \
  --fetch-workers 3 \
  --max-results 8 \
  --top-missing 5 \
  --use-qwen8-judge
```

This runs:

```text
fetch_papers.py --all-reports
evidence_audit.py for each score report
compare_scores.py
```

Use existing fetched evidence and skip fetching:

```bash
.venv/bin/python scripts/run_evidence_pipeline.py \
  --skip-fetch \
  --use-qwen8-judge
```

Use deterministic fast pipeline without LLM judge:

```bash
.venv/bin/python scripts/run_evidence_pipeline.py \
  --fetch-workers 3 \
  --max-results 8 \
  --top-missing 5
```

---

## Most common workflow

For one phage:

```bash
.venv/bin/python scripts/fetch_papers.py reports/P22_score.json \
  --max-results 5 \
  --top-missing 5

.venv/bin/python scripts/evidence_audit.py reports/P22_score.json

.venv/bin/python scripts/compare_scores.py --auto-only-aware
```

For final slower review:

```bash
.venv/bin/python scripts/evidence_audit.py reports/P22_score.json \
  --use-llm-judge \
  --llm-judge-model qwen3:8b
```

For all phages:

```bash
.venv/bin/python scripts/run_evidence_pipeline.py \
  --fetch-workers 3 \
  --max-results 8 \
  --top-missing 5 \
  --use-qwen8-judge
```

Strict external-evidence validation:

```bash
.venv/bin/python scripts/run_evidence_pipeline.py \
  --reports-dir reports \
  --outputs-dir outputs/customer-validation \
  --full-clean-rebuild \
  --precision-profile literature-90 \
  --strict-audit-integrity \
  --verify-audit-integrity \
  --use-llm-judge \
  --llm-judge-model qwen3:8b \
  --enable-llm-borderline-triage \
  --enable-iterative-fetch
```

The output root contains immutable `runs/<run-id>/` artifacts, mutable
`latest/draft` and `latest/published` projections, and the default reusable
`cache/`. A nonpublishable run updates only `latest/draft`.

This command audits the proposed score claims in the discovered DELFI JSON
files against independent literature and authoritative databases. DELFI output
is never treated as external evidence. An honest unresolved result is valid;
search effort alone cannot create confidence. The workflow does not need FASTA
and does not rerun DELFI. Optional host, therapeutic, or pairwise-separator work
remains disabled unless `--include-optional-separator-evidence` is explicitly
supplied.

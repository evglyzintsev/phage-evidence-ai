# CLI Usage Guide

This project is driven by score reports in `reports/*_score.json`, fetched literature under
`papers_auto/`, optional manual evidence under `papers/`, and audit/ranking outputs under
`outputs/`.

## Common Commands

```bash
# Fast audit of one sample using existing auto + manual evidence.
.venv/bin/python scripts/evidence_audit.py reports/T3_score.json

# Auto-only audit of one sample: use papers_auto, ignore manual papers/.
.venv/bin/python scripts/evidence_audit.py reports/T3_score.json --ignore-manual-papers

# Fetch papers for one score file.
.venv/bin/python scripts/fetch_papers.py reports/T3_score.json

# Fetch papers for every reports/*_score.json.
.venv/bin/python scripts/fetch_papers.py --all-reports

# Run the all-sample fetch -> audit -> ranking pipeline.
.venv/bin/python scripts/run_evidence_pipeline.py

# Deep iterative validation for one sample.
.venv/bin/python scripts/run_iterative_audit.py reports/T3_score.json --max-iterations 2

# Deep iterative validation with optional local Ollama paper-vs-JSON judge.
.venv/bin/python scripts/run_iterative_audit.py reports/T3_score.json --max-iterations 2 --use-llm-judge

# Regenerate ranking validation from existing audit backend JSON files.
.venv/bin/python scripts/compare_scores.py --auto-only-aware

# Show help for any command.
.venv/bin/python scripts/evidence_audit.py --help
```

## Mode Map

### Fast/default audit mode

Use:

```bash
.venv/bin/python scripts/evidence_audit.py reports/T3_score.json
```

This is deterministic and offline after evidence files already exist. It loads archived auto evidence
for the sample plus manual files in `papers/`, runs rule-based evidence routing, writes audit outputs,
and generates missing-evidence request JSON.

Use when:
- You want a quick single-sample audit.
- You already have `papers_auto/archive/<sample>/` evidence.
- You want conservative deterministic routing.

Do not use when:
- You need to fetch new literature first.
- You want to audit every sample in `reports/`.
- You need iterative targeted fetches.

### Auto-only mode

There is no literal `--auto-only` flag in the current active scripts. The active equivalent is:

```bash
.venv/bin/python scripts/evidence_audit.py reports/T3_score.json --ignore-manual-papers
```

This excludes manual PDFs/text files in `papers/` and audits only `papers_auto` evidence.

Use when:
- You want reproducible audit behavior from automatically fetched evidence only.
- You are debugging fetch output quality.

Do not use when:
- Manual papers in `papers/` are part of the intended evidence set.

### Manual+auto mode

This is the default for `evidence_audit.py`, `run_evidence_pipeline.py`, and
`run_iterative_audit.py`. It includes:
- `papers_auto/archive/<sample>/` or matching `papers_auto/current/`
- manual PDFs/text files under `papers/`

Use when:
- You want the richest available local evidence set.
- Manual curated papers are trusted and should affect the audit.

Do not use when:
- You are testing whether the auto-fetch pipeline alone is sufficient.

### LLM judge mode

Use:

```bash
.venv/bin/python scripts/evidence_audit.py reports/T3_score.json --use-llm-judge
.venv/bin/python scripts/run_iterative_audit.py reports/T3_score.json --use-llm-judge
.venv/bin/python scripts/run_evidence_pipeline.py --use-llm-judge
```

This keeps deterministic routing as the base and optionally asks a local Ollama model to judge
paper-vs-score claim routing. Default model is `llama3.1:8b`; the pipeline also has
`--use-qwen8-judge` for `qwen3:8b`.

Use when:
- Ollama is running locally and the requested model is installed.
- You want an extra conservative paper-vs-JSON routing check.

Do not use when:
- You need a fully offline deterministic run.
- The local model is not installed. In that case the audit falls back to deterministic routing and
  records LLM fallback errors in backend JSON.

### RAG mode

Use:

```bash
.venv/bin/python scripts/evidence_audit.py reports/T3_score.json --use-rag
```

RAG mode uses Ollama embeddings to retrieve top chunks for therapeutic evidence review. It is off by
default for speed. The deterministic paper-vs-JSON checks still exist.

Use when:
- You have Ollama available.
- You want narrowed therapeutic evidence retrieval for a sample without hard therapeutic red flags.

Do not use when:
- You want the fastest audit.
- The sample has hard therapeutic red flags; the audit intentionally skips embedding/RAG for speed.
- Ollama or the embedding model is unavailable.

### Deep/iterative mode

Use:

```bash
.venv/bin/python scripts/run_iterative_audit.py reports/T3_score.json --max-iterations 2
```

This runs an initial audit, reads `outputs/<sample>_missing_evidence_requests.json`, performs targeted
query-plan fetches for high-priority unresolved requests, re-audits, and writes
`outputs/<sample>_iterative_audit_state.json`.

Use when:
- You want to improve evidence coverage for weak/missing claims.
- You want persistent missing evidence marked explicitly.

Do not use when:
- You only need a fast deterministic audit.
- Network access to PubMed/Europe PMC is unavailable.
- You expect iterative fetching to force positive support; it is designed to remain conservative.

### Ranking validation mode

Use:

```bash
.venv/bin/python scripts/compare_scores.py --auto-only-aware
```

This reads `outputs/*_evidence_audit_backend.json`, unresolved iterative requests when present, and
writes:
- `outputs/ranking_validation_report.json`
- `outputs/ranking_validation_report.md`

Use when:
- Per-sample audits already exist.
- You want T3/T7 soft ties and P22 hard penalties interpreted conservatively.

Do not use when:
- You have not generated or refreshed per-sample audits.

## Active Runnable Scripts

### `scripts/fetch_papers.py`

Purpose: query Europe PMC and PubMed for score-report-specific papers, legally download open full text
when possible, classify missing full text into abstract-sufficient vs PDF-required buckets, and archive
evidence under `papers_auto/archive/<sample>/`.

Basic examples:

```bash
.venv/bin/python scripts/fetch_papers.py reports/T3_score.json
.venv/bin/python scripts/fetch_papers.py --all-reports --workers 3
.venv/bin/python scripts/fetch_papers.py reports/T3_score.json \
  --query-plan outputs/T3_missing_evidence_requests.json --targeted-only
```

Positional arguments:

| Argument | Default | What it does | Use when | Avoid when |
|---|---:|---|---|---|
| `score_file` | required unless `--all-reports` | Path to one `score.json` report. | Fetching evidence for one sample. | Using `--all-reports`. |

Optional flags:

| Flag | Default | What it changes | Use when | Avoid when |
|---|---:|---|---|---|
| `--all-reports` | false | Fetches for every `*_score.json` in `--reports-dir`. | You want to refresh all samples. | You only want one sample. |
| `--reports-dir PATH` | `<project root>/reports` | Directory scanned by `--all-reports`. | Score files are somewhere else. | Single-file fetch. |
| `--workers N` | `3` | Concurrent workers for `--all-reports`. | Fetching multiple samples. | Debugging one sample or avoiding network load. |
| `--max-results N` | `8` | Max Europe PMC/PubMed results inspected per query. | You need broader search coverage. | You want fast, low-noise fetches. |
| `--top-missing N` | `5` | Max PDF-required records in `pdf_required_top.csv` and compatibility `missing_full_text_top.csv`. | You want a larger manual-review shortlist. | You do not want manual PDF queues to grow. |
| `--no-reset` | false | Reuses/appends to the current auto evidence folder instead of clearing it. | Debugging incremental fetch behavior. | Normal clean fetches; stale files can confuse audit. |
| `--query-plan PATH` | none | Loads targeted queries from `outputs/<sample>_missing_evidence_requests.json`. | Running iterative/claim-specific follow-up searches. | Normal broad fetches. |
| `--targeted-only` | false | Runs only query-plan queries and skips broad queries. Requires useful `--query-plan`. | Iterative follow-up fetches. | Initial evidence discovery. |
| `--max-queries-per-claim N` | `5` | Limits suggested query-plan queries per claim. | Preventing huge iterative fetches. | You intentionally need all suggested queries. |

Important outputs:
- `papers_auto/current/metadata.json`
- `papers_auto/current/abstract_sufficient.csv`
- `papers_auto/current/pdf_required_top.csv`
- `papers_auto/current/pdf_required_all.csv`
- `papers_auto/current/missing_full_text_all.csv`
- archived copy under `papers_auto/archive/<sample>/`

### `scripts/evidence_audit.py`

Purpose: audit one score report against local evidence, classify claim support conservatively, generate
human and backend audit outputs, and emit targeted missing-evidence requests.

Basic examples:

```bash
.venv/bin/python scripts/evidence_audit.py reports/T3_score.json
.venv/bin/python scripts/evidence_audit.py reports/T3_score.json --ignore-manual-papers
.venv/bin/python scripts/evidence_audit.py reports/T3_score.json --use-llm-judge --llm-judge-model qwen3:8b
```

Positional arguments:

| Argument | Default | What it does | Use when | Avoid when |
|---|---:|---|---|---|
| `score_file` | required | Path to one `score.json` report. | Auditing one sample. | Running all samples; use `run_evidence_pipeline.py`. |

Optional flags:

| Flag | Default | What it changes | Use when | Avoid when |
|---|---:|---|---|---|
| `--embed-model MODEL` | `mxbai-embed-large` | Ollama embedding model used by `--use-rag`. | You have a different local embedding model. | Not using RAG. |
| `--top-k N` | `3` | Number of chunks retrieved in RAG mode. | You enabled `--use-rag` and need more/less context. | Default deterministic audits. |
| `--rebuild-cache` | false | Rebuilds cached evidence chunks/embeddings. | Evidence files changed but cache seems stale. | Normal runs; it costs time. |
| `--ignore-manual-papers` | false | Excludes manual PDFs/text files under `papers/`. | Auto-only audits. | Manual curated evidence should count. |
| `--use-rag` | false | Enables Ollama embedding/RAG for therapeutic evidence retrieval. | Deep therapeutic review and Ollama is ready. | Fast/default audit or no Ollama. |
| `--use-llm-judge` | false | Enables optional local Ollama paper-vs-JSON route judge after deterministic routing. | You want extra model-assisted routing review. | Model unavailable, or fully deterministic/offline run. |
| `--llm-judge-model MODEL` | `llama3.1:8b` | Local Ollama model for `--use-llm-judge`. | Your installed judge model differs. | Not using `--use-llm-judge`. |
| `--verify-metadata-online` | false | Reserved; current build only adds a note and keeps local deterministic metadata checks. | Tracking intent for future online verification. | Expecting real online metadata verification today. |

Important outputs:
- `outputs/<sample>_evidence_audit_backend.json`
- `outputs/<sample>_evidence_audit.md`
- `outputs/<sample>_short_description.txt`
- `outputs/<sample>_missing_evidence_requests.json`

### `scripts/run_iterative_audit.py`

Purpose: orchestrate one-sample iterative audit/fetch/audit loops. It uses `evidence_audit.py` to
generate missing-evidence requests and `fetch_papers.py --query-plan --targeted-only` to search for
claim-specific missing evidence.

Basic examples:

```bash
.venv/bin/python scripts/run_iterative_audit.py reports/T3_score.json --max-iterations 2
.venv/bin/python scripts/run_iterative_audit.py reports/T3_score.json --refetch --max-iterations 2
.venv/bin/python scripts/run_iterative_audit.py reports/T3_score.json --use-llm-judge --llm-judge-model qwen3:8b
```

Positional arguments:

| Argument | Default | What it does | Use when | Avoid when |
|---|---:|---|---|---|
| `score_file` | required | Path to one `score.json` report. | Deep validation of one sample. | All-sample batch pipeline. |

Optional flags:

| Flag | Default | What it changes | Use when | Avoid when |
|---|---:|---|---|---|
| `--max-iterations N` | `2` | Max targeted fetch/audit loops after initial audit. | Deep validation with bounded loops. | You want only a fast single audit. |
| `--max-queries-per-claim N` | `5` | Max targeted suggested queries per unresolved claim. | Preventing infinite/noisy query expansion. | You need exhaustive targeted searching. |
| `--max-results-per-query N` | `8` | Max Europe PMC/PubMed results inspected per targeted query. | Increasing coverage. | Minimizing noise/time. |
| `--top-missing N` | `5` | Max PDF-required records in actionable CSVs during fetches. | Larger manual review shortlist. | Keeping manual PDF queues tight. |
| `--refetch` | false | Runs a fresh broad fetch before initial audit even if archived evidence exists. | Existing archive is stale. | You trust current archive and want speed. |
| `--ignore-manual-papers` | false | Excludes manual files in `papers/` during each audit pass. | Auto-only iterative validation. | Manual curated evidence should count. |
| `--use-rag` | false | Enables RAG during each audit pass. | Deep therapeutic review with Ollama. | Fast/default iterative run. |
| `--use-llm-judge` | false | Enables optional local Ollama judge during each audit pass. | Extra paper-vs-JSON routing review. | Model unavailable or deterministic-only run. |
| `--llm-judge-model MODEL` | `llama3.1:8b` | Local Ollama judge model. | Your installed model differs. | Not using LLM judge. |
| `--verify-metadata-online` | false | Reserved; current audit stays locally deterministic. | Future-proofing/debug trace. | Expecting real online metadata verification today. |

Stop reasons:
- `no_high_priority_missing_evidence`
- `no_new_evidence`
- `confidence_reliability_stopped_changing`
- `max_iterations_reached`

Important outputs:
- `outputs/<sample>_iterative_audit_state.json`
- `outputs/<sample>_missing_evidence_requests_iter<N>.json`
- updated audit backend/Markdown with persistent missing evidence where applicable

### `scripts/compare_scores.py`

Purpose: rank/audit phage candidates from existing per-sample audit backend JSON files. Ranking
respects hard safety penalties and unresolved iterative evidence requests.

Basic examples:

```bash
.venv/bin/python scripts/compare_scores.py
.venv/bin/python scripts/compare_scores.py --auto-only-aware
.venv/bin/python scripts/compare_scores.py --outputs-dir outputs
```

Optional flags:

| Flag | Default | What it changes | Use when | Avoid when |
|---|---:|---|---|---|
| `--outputs-dir PATH` | `<project root>/outputs` | Directory containing `*_evidence_audit_backend.json` files and ranking output destination. | Using alternate output folders. | Default repo layout. |
| `--auto-only-aware` | false | Compatibility/no-op style flag; current ranking already reads audit backend files and unresolved iterative requests when present. | You want an explicit command matching the auto-evidence workflow. | You expect it to change filtering; it currently does not. |

Important outputs:
- `outputs/ranking_validation_report.json`
- `outputs/ranking_validation_report.md`

### `scripts/run_evidence_pipeline.py`

Purpose: all-sample orchestration for `fetch_papers.py --all-reports`, sequential per-sample
`evidence_audit.py`, and `compare_scores.py`.

Basic examples:

```bash
.venv/bin/python scripts/run_evidence_pipeline.py
.venv/bin/python scripts/run_evidence_pipeline.py --skip-fetch
.venv/bin/python scripts/run_evidence_pipeline.py --skip-fetch --use-llm-judge
```

Optional flags:

| Flag | Default | What it changes | Use when | Avoid when |
|---|---:|---|---|---|
| `--reports-dir PATH` | `<project root>/reports` | Directory containing `*_score.json`. | Alternate report folder. | Default repo layout. |
| `--outputs-dir PATH` | `<project root>/outputs` | Project output root containing immutable runs and latest projections. | Alternate output root. | Mixing unrelated projects in one root. |
| `--cache-root PATH` | `<outputs-dir>/cache` | Explicit durable cache location. | A deliberately external cache is required. | Normal runs; keep the default cache under the output root. |
| `--legacy-flat-outputs` | false | Uses the historical flat output layout. | Compatibility-only integrations. | New customer runs. |
| `--skip-fetch` | false | Uses existing `papers_auto/archive` evidence instead of fetching. | Evidence already exists or network unavailable. | Evidence is stale/missing. |
| `--skip-audit` | false | Does not regenerate per-sample audits. | Only refreshing ranking from existing audits. | Audit inputs changed. |
| `--skip-compare` | false | Does not regenerate ranking reports. | Only fetching/auditing. | You need updated rankings. |
| `--fetch-workers N` | `3` | Concurrent workers for fetch phase. | Multiple score files. | Debugging fetches or avoiding network load. |
| `--max-results N` | `8` | Fetch result limit per query. | More coverage. | Faster/lower-noise runs. |
| `--top-missing N` | `5` | Actionable PDF-required shortlist size per sample. | Larger manual review queue. | Keeping review queue small. |
| `--no-reset-fetch` | false | Reuses per-sample batch fetch folders. | Debugging incremental fetches. | Clean all-sample fetches. |
| `--embed-model MODEL` | `mxbai-embed-large` | Ollama embedding model for RAG. | Using `--use-rag` with another model. | Not using RAG. |
| `--top-k N` | `3` | RAG chunk count. | Tuning RAG. | Default deterministic pipeline. |
| `--rebuild-cache` | false | Rebuilds audit caches. | Evidence changed and cache may be stale. | Normal fast runs. |
| `--ignore-manual-papers` | false | Auto-only audit phase. | Testing auto evidence only. | Manual curated evidence should count. |
| `--use-rag` | false | Enables RAG during audits. | Deep therapeutic review with Ollama. | Fast/default pipeline. |
| `--use-llm-judge` | false | Enables local Ollama paper-vs-JSON judge. | Extra routing review. | Deterministic/offline runs. |
| `--llm-judge-model MODEL` | `llama3.1:8b` | Judge model for `--use-llm-judge`. | Installed model differs. | Not using LLM judge. |
| `--use-qwen8-judge` | false | Shortcut for `--use-llm-judge --llm-judge-model qwen3:8b`. | You have `qwen3:8b` installed. | You want another model. |
| `--verify-metadata-online` | false | Reserved; current audit uses local metadata checks only. | Trace future online verification intent. | Expecting active online metadata verification. |
| `--continue-on-audit-error` | false | Continues remaining audits after one sample fails. | Batch debugging. | You want fail-fast behavior. |

Important output:
- `outputs/runs/<run-id>/reports/ranking_validation_report.md`
- `outputs/runs/<run-id>/reports/ranking_validation_report_full.md`
- `outputs/runs/<run-id>/reports/ranking_validation_report.json`
- `outputs/latest/draft/run_pointer.json`

For the most reliable external-scientific-consistency result, use a clean
strict run with local judgment enabled:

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

The score JSONs are proposed claims, not independent evidence. The pipeline
does not require FASTA and does not rerun DELFI. Wrong-domain records cannot
support a claim, unresolved material claims remain visible, and optional host,
therapeutic, or separator work requires an explicit
`--include-optional-separator-evidence`.

## Legacy Runnable Snapshots

The following scripts are runnable but live under `scripts/1st pull/`, which appears to be a legacy
snapshot directory. Prefer the active scripts above unless you are comparing historical behavior.

### `scripts/1st pull/fetch_papers.py`

```bash
.venv/bin/python 'scripts/1st pull/fetch_papers.py' reports/T3_score.json
```

Flags: `score_file`, `--max-results` default `8`, `--top-missing` default `5`, `--no-reset`.

### `scripts/1st pull/evidence_audit.py`

```bash
.venv/bin/python 'scripts/1st pull/evidence_audit.py' reports/T3_score.json
```

Flags: `score_file`, `--embed-model` default from legacy script, `--top-k` default from legacy script,
`--rebuild-cache`, `--ignore-manual-papers`, `--use-rag`.

### `scripts/1st pull/compare_scores.py`

```bash
.venv/bin/python 'scripts/1st pull/compare_scores.py' --outputs-dir outputs
```

Flags: `--outputs-dir` default from legacy script.

## Recommended Workflows

### A. Fast Screening Workflow

Use this when you want quick, conservative per-sample results from existing evidence.

```bash
.venv/bin/python scripts/evidence_audit.py reports/T3_score.json
.venv/bin/python scripts/evidence_audit.py reports/T7_score.json
.venv/bin/python scripts/evidence_audit.py reports/P22_score.json
.venv/bin/python scripts/compare_scores.py --auto-only-aware
```

For auto-only screening:

```bash
.venv/bin/python scripts/evidence_audit.py reports/T3_score.json --ignore-manual-papers
```

### B. Deep/Iterative Validation Workflow

Use this when weak/missing evidence should trigger targeted follow-up searches.

```bash
.venv/bin/python scripts/run_iterative_audit.py reports/T3_score.json --max-iterations 2
.venv/bin/python scripts/run_iterative_audit.py reports/T7_score.json --max-iterations 2
.venv/bin/python scripts/run_iterative_audit.py reports/P22_score.json --max-iterations 2
.venv/bin/python scripts/compare_scores.py --auto-only-aware
```

Use `--refetch` if the broad evidence archive is stale:

```bash
.venv/bin/python scripts/run_iterative_audit.py reports/T3_score.json --refetch --max-iterations 2
```

### C. Ranking Validation Workflow

Use this after per-sample audits exist.

```bash
.venv/bin/python scripts/compare_scores.py --auto-only-aware
```

Read:
- `outputs/ranking_validation_report.md`
- `outputs/ranking_validation_report.json`

Interpretation rules:
- Same-tier/same-genomic-score candidates remain soft ties unless clean direct evidence separates them.
- Unresolved high-priority therapeutic requests prevent strong same-tier therapeutic ordering.
- Hard safety flags cannot be rescued by more literature.

### D. Debug/Development Workflow

Use this when changing code or investigating evidence behavior.

```bash
# Install dependencies (once).
.venv/bin/python -m pip install -r requirements.txt

# Run the full test suite. Use pytest: `unittest discover` silently skips the
# plain test functions in tests/test_issue74_canonical_writers.py.
.venv/bin/python -m pytest -q tests

# Rebuild audit caches after changing evidence parsing/routing.
.venv/bin/python scripts/evidence_audit.py reports/T3_score.json --rebuild-cache

# Inspect auto-only behavior.
.venv/bin/python scripts/evidence_audit.py reports/T3_score.json --ignore-manual-papers

# Reuse current fetch folder for incremental fetch debugging.
.venv/bin/python scripts/fetch_papers.py reports/T3_score.json --no-reset

# Run all-sample pipeline but keep going if one audit fails.
.venv/bin/python scripts/run_evidence_pipeline.py --continue-on-audit-error
```

## Unclear, Reserved, Or Missing Flags

- `--auto-only`: referenced in some workflow language, but not implemented as a literal active CLI flag.
  Use `--ignore-manual-papers` instead.
- `--verify-metadata-online`: accepted by audit/pipeline/iterative commands, but current code records that
  online verification is not implemented and continues with deterministic local metadata checks.
- `--auto-only-aware`: accepted by `compare_scores.py`, but current ranking already reads backend audit
  files and unresolved iterative requests when present. Treat it as a compatibility/clarity flag.
- `--use-rag`: still present, but off by default. It requires local Ollama embedding support and may be
  skipped for samples with hard therapeutic red flags.
- `--use-llm-judge`: requires a local Ollama model. If the model is missing, deterministic routing is used
  and fallback errors are recorded.

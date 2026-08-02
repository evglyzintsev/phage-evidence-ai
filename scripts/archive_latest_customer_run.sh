#!/bin/zsh
set -euo pipefail

ROOT="/Users/evgenshlep/phage-evidence-ai"
USER_DESKTOP="/Users/evgenshlep/Desktop"
PY="$ROOT/.venv/bin/python"

CURRENT_USER=$(/usr/bin/id -un)

if [[ "$CURRENT_USER" == "root" ]]; then
  print -u2 "Refusing to run as root."
  print -u2 "Exit this shell first, then run the script as evgenshlep."
  exit 77
fi

if [[ "$CURRENT_USER" != "evgenshlep" ]]; then
  print -u2 "Unexpected user: $CURRENT_USER"
  exit 78
fi

OUTPUT_ROOT="${1:-}"

if [[ -z "$OUTPUT_ROOT" ]]; then
  OUTPUT_ROOT=$(
    /bin/ls -td "$ROOT"/outputs/customer-genomic-safety-* 2>/dev/null \
      | /usr/bin/head -1
  )
fi

if [[ -z "${OUTPUT_ROOT:-}" || ! -d "$OUTPUT_ROOT" ]]; then
  print -u2 "No customer output root found."
  print -u2 "You may pass one explicitly:"
  print -u2 "scripts/archive_latest_customer_run.sh /path/to/output-root"
  exit 1
fi

POINTER="$OUTPUT_ROOT/latest/draft/run_pointer.json"

if [[ -f "$POINTER" ]]; then
  RUN_ID=$("$PY" -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    print(json.load(f)["run_id"])
' "$POINTER")

  RUN_DIR="$OUTPUT_ROOT/runs/$RUN_ID"
else
  RUN_DIR=$(
    /bin/ls -td "$OUTPUT_ROOT"/runs/run-* 2>/dev/null \
      | /usr/bin/head -1
  )

  if [[ -z "${RUN_DIR:-}" ]]; then
    print -u2 "No run directory found inside:"
    print -u2 "$OUTPUT_ROOT"
    exit 1
  fi

  RUN_ID="${RUN_DIR:t}"
fi

if [[ ! -d "$RUN_DIR" ]]; then
  print -u2 "Run directory does not exist:"
  print -u2 "$RUN_DIR"
  exit 1
fi

STAMP=$(/bin/date +"%Y%m%d-%H%M%S")
NAME="phage-audit-debug-${RUN_ID}-${STAMP}"
STAGE="$USER_DESKTOP/$NAME"
ARCHIVE="$USER_DESKTOP/$NAME.tar.gz"

/bin/mkdir -p \
  "$STAGE/run" \
  "$STAGE/source/scripts" \
  "$STAGE/source/tests" \
  "$STAGE/inputs" \
  "$STAGE/config" \
  "$STAGE/meta"

print "Archiving:"
print "$RUN_DIR"

/usr/bin/rsync -a \
  --exclude='*.pdf' \
  --exclude='*.npy' \
  --exclude='*.npz' \
  --exclude='*.pkl' \
  --exclude='*.bin' \
  --exclude='__pycache__/' \
  "$RUN_DIR/" \
  "$STAGE/run/"

/usr/bin/rsync -a \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='*.zip' \
  --exclude='*.tar.gz' \
  --exclude='*.log' \
  --exclude='.DS_Store' \
  "$ROOT/scripts/" \
  "$STAGE/source/scripts/"

/usr/bin/rsync -a \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='*.zip' \
  --exclude='*.tar.gz' \
  --exclude='*.log' \
  --exclude='.DS_Store' \
  "$ROOT/tests/" \
  "$STAGE/source/tests/"

INPUT_DIR=$("$PY" - "$RUN_DIR" <<'PY'
import json
import pathlib
import sys

run_dir = pathlib.Path(sys.argv[1])

candidates = [
    run_dir / "traces" / "scientific_run_context.json",
    run_dir / "reports" / "ranking_validation_report.json",
]

for path in candidates:
    if not path.is_file():
        continue

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        continue

    possible = [
        data.get("reports_dir"),
        data.get("pipeline_execution_context", {}).get("reports_dir"),
        data.get("scientific_run_context", {}).get("reports_dir"),
    ]

    for value in possible:
        if isinstance(value, str) and pathlib.Path(value).is_dir():
            print(value)
            raise SystemExit

print("")
PY
)

if [[ -n "$INPUT_DIR" && -d "$INPUT_DIR" ]]; then
  /usr/bin/rsync -a \
    --exclude='.DS_Store' \
    "$INPUT_DIR/" \
    "$STAGE/inputs/"
else
  /usr/bin/find "$ROOT/reports" \
    -maxdepth 1 \
    -type f \
    -name '*_score.json' \
    -exec /bin/cp -p {} "$STAGE/inputs/" \;
fi

if [[ -d "$ROOT/environments" ]]; then
  /usr/bin/rsync -a "$ROOT/environments/" "$STAGE/config/environments/"
fi

if [[ -f "$ROOT/docs/EXTERNAL_SCREENING_SETUP.md" ]]; then
  /bin/mkdir -p "$STAGE/config/docs"
  /bin/cp -p \
    "$ROOT/docs/EXTERNAL_SCREENING_SETUP.md" \
    "$STAGE/config/docs/"
fi

cd "$ROOT"

/usr/bin/git rev-parse HEAD > "$STAGE/meta/git_commit.txt"
/usr/bin/git status --short > "$STAGE/meta/git_status.txt"
/usr/bin/git log -20 --oneline > "$STAGE/meta/git_recent_commits.txt"
/usr/bin/git diff --stat > "$STAGE/meta/git_diff_stat.txt"
/usr/bin/git diff -- scripts tests > "$STAGE/meta/git_uncommitted_code.diff"

/usr/bin/find "$RUN_DIR" -type f \
  | /usr/bin/sort \
  > "$STAGE/meta/run_file_tree.txt"

{
  print "User: $CURRENT_USER"
  print "Project root: $ROOT"
  print "Output root: $OUTPUT_ROOT"
  print "Run ID: $RUN_ID"
  print "Run directory: $RUN_DIR"
  print "Created: $(/bin/date +"%Y-%m-%dT%H:%M:%S%z")"
} > "$STAGE/meta/run_sources.txt"

RUN_TIMESTAMP="${${OUTPUT_ROOT:t}#customer-genomic-safety-}"
SUITE_SELECTION=$("$PY" - "$RUN_ID" "$RUN_TIMESTAMP" <<'PY'
import json
import pathlib
import sys

run_id, run_timestamp = sys.argv[1:]
candidates = []
for log_path in pathlib.Path("/tmp").glob("customer-genomic-safety-suite-*.log"):
    metadata_path = log_path.with_suffix(log_path.suffix + ".meta.json")
    if not metadata_path.is_file():
        continue
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        continue
    if (
        metadata.get("run_id") != run_id
        and metadata.get("run_timestamp") != run_timestamp
    ):
        continue
    candidates.append((log_path.stat().st_mtime, log_path, metadata_path))
if not candidates:
    raise SystemExit(
        "No full-suite log with matching run metadata was found for "
        f"{run_id} / {run_timestamp}"
    )
_, log_path, metadata_path = max(candidates)
print(f"{log_path}\t{metadata_path}")
PY
)
SUITE_LOG="${SUITE_SELECTION%%$'\t'*}"
SUITE_META="${SUITE_SELECTION#*$'\t'}"
SUITE_COMMIT=$("$PY" -c '
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8"))["commit_hash"])
' "$SUITE_META")
CURRENT_COMMIT=$(/usr/bin/git rev-parse HEAD)
if [[ "$SUITE_COMMIT" != "$CURRENT_COMMIT" ]]; then
  print -u2 "Full-suite log commit does not match the archived source commit."
  print -u2 "Suite: $SUITE_COMMIT"
  print -u2 "Source: $CURRENT_COMMIT"
  exit 79
fi
/bin/cp -p "$SUITE_LOG" "$STAGE/meta/full_suite.log"
/bin/cp -p "$SUITE_META" "$STAGE/meta/full_suite_metadata.json"

for LOG in \
  /tmp/generalized_genomic_safety_final_suite_v3.log \
  /tmp/generalized_genomic_safety_final_suite.log \
  /tmp/phage-full-suite-final.log
do
  if [[ -f "$LOG" ]]; then
    /bin/cp -p "$LOG" "$STAGE/meta/${LOG:t}"
  fi
done

{
  print "Python:"
  "$PY" --version
  print
  print "Git:"
  /usr/bin/git --version
  print
  print "System:"
  /usr/bin/sw_vers
  /usr/bin/uname -a
} > "$STAGE/meta/runtime_versions.txt" 2>&1

/usr/bin/find "$STAGE" -type f \
  -exec /usr/bin/shasum -a 256 {} \; \
  | /usr/bin/sort \
  > "$STAGE/meta/bundle_contents_sha256.txt"

print "Creating archive..."

/usr/bin/tar -czf "$ARCHIVE" \
  -C "$USER_DESKTOP" \
  "$NAME"

/usr/bin/shasum -a 256 "$ARCHIVE" \
  | /usr/bin/tee "$ARCHIVE.sha256"

print
print "ARCHIVE CREATED SUCCESSFULLY:"
print "$ARCHIVE"
/usr/bin/du -h "$ARCHIVE"

/usr/bin/open -R "$ARCHIVE"

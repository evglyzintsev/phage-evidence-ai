# External genomic screening setup

Scientific runs never install software or update databases. Install and freeze
the two capabilities first, then use the single diagnostic command below.

## Pinned runtimes

Use separate environments so their dependency graphs remain isolated:

```bash
micromamba create -f environments/amrfinderplus-4.2.7.yml
micromamba create -f environments/pharokka-1.7.3.yml
```

AMRFinderPlus is pinned to `4.2.7`. Populate a dedicated database directory
once with that environment's `amrfinder_update`, then freeze it. Record the
exact string in its `version.txt`, the release date, and a SHA-256 manifest of
the directory. The audit refuses a directory without declared version and date;
it never updates this database.

Pharokka is pinned to `1.7.3` and the immutable `v1.4.0-v2` database archive
published 2023-08-23:

- archive:
  `https://zenodo.org/records/8276347/files/pharokka_v1.4.0_databases.tar.gz`
- expected MD5: `c21144209b993c06fae2dac906d73b96`

Verify the archive checksum before extracting it. Database downloads and
environment creation are explicit setup operations, never pipeline side
effects.

## One diagnostic command

Set the executable and frozen database locations, then run:

```bash
AMRFINDER_EXECUTABLE=/absolute/path/to/amrfinder \
AMRFINDER_DATABASE=/absolute/path/to/frozen/amrfinder/database \
AMRFINDER_DATABASE_VERSION="$(head -n 1 /absolute/path/to/frozen/amrfinder/database/version.txt)" \
AMRFINDER_DATABASE_DATE=YYYY-MM-DD \
PHAROKKA_EXECUTABLE=/absolute/path/to/pharokka.py \
PHAROKKA_DATABASE=/absolute/path/to/pharokka_v1.4.0_databases \
PHAROKKA_DATABASE_VERSION=1.4.0-v2 \
PHAROKKA_DATABASE_DATE=2023-08-23 \
.venv/bin/python scripts/screening_capabilities.py diagnose \
  --verify-fixture \
  --phi29-reference-fixture-dir tests/fixtures/phi29_lifecycle/genome_reference \
  --artifact-dir outputs/phi29_external_screening_diagnostic
```

The command verifies executable versions, database identity metadata and the
deterministic detected/no-detected parser fixtures. A zero exit code means both
external capabilities are executable. Exit code 2 means the emitted JSON
contains a precise capability blocker. It does not imply a scientific
no-marker result.

## Runtime provenance and cache identity

Every completed result records the canonical reference accession and version,
FASTA SHA-256, tool/database versions and date, parameters, parser schema,
output SHA-256, and the fact that the reference sequence is not necessarily the
exact DELFI input. Cache keys contain all of those scientific identity fields.

AMRFinderPlus screens AMR and virulence categories with `--nucleotide --plus`.
Pharokka/PHROGs independently screens annotated marker calls for integrase,
recombinase, transposase, excisionase, prophage/lysogeny, temperate repressors,
and attachment sites. Neither screen's negative result proves biological
absence outside its configured database, gene-calling and threshold limits.

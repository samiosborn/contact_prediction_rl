---
name: scientific-artefact-publishing
description: Use when generating scientific figures or simulator renders, archiving trained policies or model checkpoints, publishing evaluation results or experimental datasets, preparing figures and evidence for presentations or papers, or restoring previously published research artefacts from this repository's private Hugging Face archive.
---

# Scientific artefact publishing

Repository-specific archive ID, layout, schemas and commands are in `docs/artifacts.md`. The tool is `scripts/maintenance/hub_artifacts.py`. Publishing needs explicit user authorisation.

## Workflow

1. Identify the experiment and the claim each output supports.
2. Record source revisions, `git status --porcelain`, commands, inputs with SHA-256, and environment. Note dirty trees.
3. Generate or locate the approved outputs; archive approved bytes, never a regeneration substituted silently.
4. Keep outputs in ignored directories (`git check-ignore -v <file>`).
5. Write the interpretation and limitations into `provenance.json`; keep any original capture record unchanged and add later findings separately.
6. Stage a bundle under `outputs/hub-staging/<family>_<date>_v<N>/`; run `manifest` then `verify`.
7. Confirm the repository-owned archive is private and of the right type, read its head, and check that the destination path is unused.
8. Publish with `publish --parent-commit <head> --confirm` to a fresh versioned path.
9. Never overwrite or delete published files.
10. Run `restore-verify` into an empty ignored directory with a new `--cache-dir`; verify the full bundle and, separately, each consumer-required file.
11. Record the returned 40-hex commit.
12. Write or update `artifacts.json` from the verified restore (`--write-pointer`), with explicit `repo_type`.
13. Document restore and regeneration commands next to the pointer.
14. Before committing, inspect every staged path and size, run `git diff --check` and tests; no generated binaries.
15. Return consumer references: ID, description, document path, source repository, `repo_id`, `repo_type`, `path`, `revision`, `sha256`, `size_bytes`, plus caveats and the single-file download command.

## Situations

- **Dirty checkout:** record the status and script hashes; never present the base commit as the exact generator.
- **Concurrent development:** do not switch branches, stash or commit other people's changes; commit only your paths.
- **Missing history:** record unknown values as `null` or "unknown" with a note; never infer checkpoints, seeds or revisions.
- **Non-deterministic GPU rendering:** archive the approved bytes; claim pixel or byte equality only where measured, naming the hardware.
- **Failed upload or moved head:** nothing is published until the commit returns; re-read the head, inspect the new commits, confirm the path is unused and retry with the new parent. Never force.
- **Checksum failure:** stop, report both digests, and modify neither file.
- **Equivalent archive exists:** if a verified identical file is already in this repository's archive, reuse its pointer instead of uploading again.
- **Corrected or superseded figure:** publish `_v<N+1>`, name the superseded version in its provenance, and keep the old version.
- **Model checkpoints:** use `model-checkpoints/<run>/` with the checkpoint, env/agent YAML, command, Git revision and diff, simulator versions and evaluation stdout.

## Claims

Exact archival restoration does not establish byte-identical regeneration, figure-generation reproducibility, experimental reproducibility or scientific validity. State each claim separately, and only when it has been verified.

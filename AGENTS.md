# Agent instructions

## Scientific artefact storage (mandatory)

- Git stores source code, tests, configuration, documentation and lightweight `artifacts.json` pointers. Essential simulation assets keep their existing conventions.
- Generated scientific figures, simulator renders, trained checkpoints, replay buffers, evaluation outputs and other substantial experimental outputs belong in this repository's private Hugging Face archive `samiosborn/contact_prediction_rl` (type `model`), never in Git.
- Write generated outputs to ignored directories (`outputs/`, `logs/`). Never `git add -f` them, or rename, compress or re-encode them to evade ignore rules.
- Document scientific provenance (source revision, dirty-tree status, command, inputs, limitations) for every published bundle. Do not invent missing historical metadata.
- Published artefacts must be referenced by an immutable 40-hex Hub revision, size in bytes and SHA-256, and must be independently verified by restoration from a fresh cache before pointers are committed.
- Never overwrite, delete or silently supersede published artefacts; publish corrections to a new versioned path.
- Publishing to the Hub requires explicit user authorisation. Git LFS changes and Git history rewriting require separate explicit approval.
- Inspect every staged path and size (`git diff --cached --stat`) before every commit.
- For any task that generates, archives, restores or cites scientific artefacts, load and follow `.agents/skills/scientific-artefact-publishing/SKILL.md`. Technical details are in `docs/artifacts.md`.

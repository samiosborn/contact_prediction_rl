# Research artifact storage

**Git** holds source code, tests, configuration, essential simulation assets (robot USD and meshes under `src/contact_prediction_rl/assets/`, validated grasp snapshots under `data/`), documentation, small provenance records and `artifacts.json` pointers.

**The private Hugging Face repository** `samiosborn/contact_prediction_rl` (type `model`) holds generated research artifacts, pinned to immutable 40-hex commits: figures and renders, evaluation outputs, trajectories, trained checkpoints and other experimental outputs. Only this repository publishes there, and other repositories do not publish here.

Policy is in [AGENTS.md](../AGENTS.md); the operational workflow is in [the publishing skill](../.agents/skills/scientific-artefact-publishing/SKILL.md).

## Hub layout

| Path | Contents |
|---|---|
| `experimental/evidence/<family>_<YYYY-MM-DD>_v<N>/` | Figure and evidence bundles. The date is the archive date; experiment dates are recorded in the bundle's `provenance.json`. |
| `model-checkpoints/<run>/` | Trained checkpoints with their env/agent YAML, command, Git revision and diff, and evaluation stdout (add when first used). |
| `evaluations/<name>_<YYYY-MM-DD>_v<N>/` | Evaluation datasets (add when first used). |

Each bundle contains its files, `provenance.json`, `REPRODUCE.md` where relevant, and `bundle-manifest.json`. Published paths are never overwritten or deleted. A corrected or superseded bundle goes into a new `_v<N+1>` directory whose `provenance.json` names the version it supersedes; Git pointers then move to the new version while the old revision stays retrievable.

### Published bundles

| Bundle | Commit | Pointer |
|---|---|---|
| `experimental/evidence/contact_benchmarks_2026-12-08_v1/` (22 files, 2,982,973 bytes) | `42dc65da9edd16fa9088a66e7d88a48dbc4b6acb` | [`scripts/benchmarks/artifacts.json`](../scripts/benchmarks/artifacts.json) |

## Schemas

`bundle-manifest.json` (unchanged from `tactile-adaptation-rl`): `{"bundle", "description", "source_revision", "files": {"<relative path>": {"sha256", "size_bytes"}}}`. It lists every file of the bundle except itself.

`artifacts.json` uses the `tactile-hub-artifact-pointer` schema, version 1, with its original field meanings:

| Field | Meaning |
|---|---|
| `repository` | Hub repository ID. |
| `repo_type` | `model` or `dataset`. Required in new pointers; absent in legacy pointers, where it means `model`. |
| `files[].path` | Relative restore path (under `--into`). |
| `files[].hub_path`, `files[].revision` | Exact Hub file path and full 40-hex commit. |
| `files[].sha256`, `files[].size_bytes` | Verified digest and size. |
| `files[].description` | Optional scientific description. |
| `source_repository`, `provenance`, `generator_revision`, `original_base_revision`, `original_worktree_state`, `regeneration_command` | Optional, informational. Unverified values are written as unknown or inferred, never as fact. |

## Tooling

`scripts/maintenance/hub_artifacts.py` needs only the Python standard library and `huggingface_hub`, so it runs without Isaac Sim or a GPU:

```bash
H="uv run --no-project --with huggingface_hub==1.16.1 python -I scripts/maintenance/hub_artifacts.py"
$H manifest outputs/hub-staging/<bundle> --description "..."
$H verify outputs/hub-staging/<bundle>
$H publish outputs/hub-staging/<bundle> --repo-id samiosborn/contact_prediction_rl --repo-type model \
  --path-in-repo experimental/evidence/<bundle> --parent-commit <current head> --confirm
$H restore-verify --repo-id samiosborn/contact_prediction_rl --repo-type model --revision <commit> \
  --path-in-repo experimental/evidence/<bundle> --into outputs/hub-restore/<new dir> \
  --cache-dir "$(mktemp -d)" [--file <path>] [--write-pointer <dir>/artifacts.json --pointer-metadata meta.json]
$H fetch <dir>/artifacts.json --into outputs/hub-restore/<dir> [--file <path>] [--cache-dir <dir>]
```

`publish` verifies the bundle, refuses a non-private repository, a moved head or an occupied path, and commits with a parent-commit guard. If the head has moved, inspect the new commits, confirm the path is still unused and retry with the new parent. `restore-verify` requires an empty Git-ignored destination; with a fresh `--cache-dir` it proves the remote bytes, which a warm cache does not. Hub failures are reported by exception type and HTTP status only.

Authenticate locally with `hf auth login`; the token stays in the Hugging Face config directory, which is separate from `--cache-dir`. Never commit or print tokens.

## Local directories and ignore policy

`outputs/`, `logs/`, `videos/` and `wandb/` are ignored. Generate into `outputs/<name>/`, stage bundles in `outputs/hub-staging/`, restore into `outputs/hub-restore/`. `fetch` refuses destinations that are not Git-ignored. Do not force-add generated files or use Git LFS for new research outputs; existing LFS rules for USD assets and `*.pt` are unchanged.

## Consumers and recovery

Another repository retrieves a single file without cloning this one:

```bash
hf download samiosborn/contact_prediction_rl <hub_path> --repo-type model --revision <commit> --local-dir <dir>
sha256sum <dir>/<hub_path>
```

It copies `repository`, `repo_type`, `hub_path`, `revision`, `sha256` and `size_bytes` from the pointer. After local loss, run `fetch` on the pointer. An immutable revision identifies exact bytes but does not guarantee access: deleting the repository, revoking access or changing visibility makes it unavailable, so keep the repository private and undeleted.

## Verification claims

Keep these separate: exact archival restoration (proved by fresh-cache `restore-verify`), byte-identical regeneration, figure-generation reproducibility, experimental reproducibility, and scientific validity. Archival establishes only the first.

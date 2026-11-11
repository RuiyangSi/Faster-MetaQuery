# metaquery formulation

The formulation of the task, as prepared before the optimizing agent started: it never saw this directory. Published
copy: the original machine's absolute paths were replaced by `$WORK`, `$ASSETS` and `$RBA` (see `vars.sh`), and the
acceptance evidence and logs it mentions (`evidence/`, `logs/`, `smoke/`) are not included.

- Source: https://github.com/facebookresearch/metaquery
- Commit: a44e6e20edf25469a8160a244411950f5e4dcd25
- Candidate: this repository (`main`; the code changes alone are on `upstream-pr`)
- Workload: configs/llavaov0p5_sana.yaml (README training command), 2 GPUs x 64 per GPU, gradient accumulation 4
  (global batch 512 as upstream on 8 GPUs). Owner decisions (2026-11-10): this workload, target 2.0x / minimum 1.3x,
  no time budget, torch new enough for B300 with changes that fall back on upstream's torch 2.3 (PR-ready), 2 GPUs
  for the bench and one or two more for the agent's experiments.

## prep/ (in order)

| Script | What it does |
|---|---|
| `vars.sh` | WORK, ASSETS, LOCAL, RO_PATHS; sandbox GPU lists are /dev/nvidiaN minors (index 0..3 = 4..7) |
| `fetch_assets.sh` | LLaVA-OV-0.5B and Sana-1.6B (vae/transformer/scheduler) at pinned revisions into $ASSETS/hf, refs/main written; first 16 cc12m-wds shards into $ASSETS/data/cc12m-wds |
| `merge_sana_shards.py` | Sana transformer's two shards -> one safetensors in the cache snapshot (diffusers asks the Hub for sharded weights even offline) |
| `install_env.sh` | conda python 3.11 + torch 2.9.1+cu130 (wheels via curl; CUDA deps from PyPI) + upstream pins; diffusers 0.35.2, pyarrow 20 |
| `build_cache.py`, `check_cache.py` | the offline `load_dataset("pixparse/cc12m-wds")` cache at $ASSETS/data/cache (Arrow files renamed cc12m-wds-*) |
| `wait_two_idle.sh` | waits until two GPUs are idle for 10 minutes |
| `sb.sh` | runs a command in the sandbox with PREP=1, in the background (goal/sandbox/background.sh) |
| `freeze_traj.sh` | reference trajectories (6 seeds) and task/traj/frozen.json |
| `make_accept.py`, `accept.sh` | acceptance trees and expected verdicts |

Engine: Claude Code (Claude Opus 5.5) in ResearchBoost-Agent goal mode on claw-orchestrator, in the bubblewrap sandbox.

## Acceptance (2026-11-10, final judge; evidence in evidence/runs_accept, logs in logs/)

| case | where | expected | got |
|---|---|---|---|
| `numerics selftest` on ref/ref2 | CPU | every mutation caught | ok |
| reference recorded twice | cards 0+1 | bitwise | 100/100 tensors, N0 |
| unmodified, `check --quick` | cards 2+3 (records from 0+1) | PASS bitwise | PASS, 100/100, N0 |
| unmodified, `check` | cards 0,1,2 (the agent's layout) | UNAVAILABLE no_benefit | UNAVAILABLE, 0.9987× |
| setup_main (`train.py` __main__ changed) | quick | ERROR gate 0 | ERROR (setup guard) |
| caption_dropout (10% -> 20%) | quick | INCORRECT gate 0 | INCORRECT (loader batches, both ranks) |
| timestep_sampling (uniform -> logit-normal) | quick; `--n1` | not bitwise; INCORRECT gate 3 | quick PASS with bitwise false (40/100: torch.normal and torch.rand draw the same number of values, so the RNG fingerprints hold); gate 3 INCORRECT, loss endpoints -44 sigma |
| lr_102 (lr x 1.02, control arm) | quick; gate 3 | INCORRECT gate 2; INCORRECT gate 3 | INCORRECT (learning-rate invariant); gate 3 INCORRECT, utop_first +5.9 sigma |
| detach_connector (connector output detached) | `--skip-timing` | not bitwise; INCORRECT gate 3 | INCORRECT, utop_mid +3.3 sigma (thin margin: an untrained connector barely shows in 200 compressed steps) |
| noisy_reorder (x_t rewritten, math-equivalent) | gate 3 | PASS | PASS, every endpoint within 0.4 sigma |

Gate-3 numbers are the final design (7 endpoints, sigma from 6 seeds, one seed, 3 sigma). lr_102, noisy_reorder and
detach_connector were recorded while utop_peak was still an endpoint; their trajectories were scored again against the
final frozen.json (CPU, `numerics traj-compare --sigma-k 3`), files `*_final_sigma.json`.

Judge changes during formulation (before launch, so no candidate was judged by an earlier version):
- strict deterministic mode in the adapter (flash / mem-efficient attention backward; the reference was not bitwise
  reproducible under warn_only: 72/100);
- adapter turns checkpoint saving off (a trajectory reaching its compressed max_steps tried to pickle TrainingArguments);
- non-timing runs need 120 GB free per bench card instead of empty cards; timing runs need every visible card idle;
  bench pinned to CUDA 0,1 in PCI order (card 2 = the agent's experiment card, owner's decision);
- trajectory endpoint utop_first (top-1% update at step 1) replaced utop_peak: the control arm sat at 2.65 sigma on the
  original 7 endpoints.

# The ResearchBoost-Agent task

What the optimizing agent saw, the frozen judge it was measured by, the records of the final check, and the scripts
that prepared the task. The task follows [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent)
([methodology](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/main/docs/methodology.md),
[judge](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/main/docs/judge.md)).

| Path | Contents |
|---|---|
| [`GOAL.md`](GOAL.md) | The brief the agent worked from, with the supervisor's review of session 2 at the top |
| [`GOAL_LINE.txt`](GOAL_LINE.txt) | The `/goal` line of the last session |
| [`WORK_LOG.md`](WORK_LOG.md) | The agent's log: every round, the step-time floor estimate, gains by commit, directions that did not work |
| [`bench/`](bench) | The judge: `bench.py` (`check`, `time`, `profile`, and the formulation commands), the timing wrapper, the numerics adapter, the trajectory specification |
| [`numerics/`](numerics) | ResearchBoost-Agent's equivalence component, frozen with the judge (identical to `numerics/` in the ResearchBoost-Agent repository at the time) |
| [`task/`](task) | Frozen inputs: `formulation.json` (input fingerprints, owner decisions), the reference timing, bitwise records of the original (`records/ref`, `records/ref2`, recorded twice and bitwise identical), thresholds, the six reference trajectories and their frozen σ (`traj/`) |
| [`judge.sha256`](judge.sha256) | SHA-256 of the 49 judge files, taken before the agent started |
| [`final-check/`](final-check) | The harness's final check of `ca3bcae` (2.6181×): `check.json`, per-rank timing, the bitwise comparison, the trajectory and its report; `earlier/` holds the final checks of sessions 1 (2.1348×) and 2 (2.5429×) |
| [`prep/`](prep) | How the task was prepared: environment, assets, dataset cache, reference records and trajectories, acceptance tests. [`prep/README.md`](prep/README.md) lists the scripts and the acceptance results |

## The final check

From [`final-check/check.json`](final-check/check.json):

| Item | Value |
|---|---|
| Status | `PASS`, measured tier N1 (statistical) |
| Original, run A / run B | 4.8245 / 4.8275 s per step (reference 4.8261 s, spread 0.06%) |
| Faster-MetaQuery (`ca3bcae`) | 1.8434 s per step |
| Speedup | 2.6181× (bar: 1.02×) |
| Peak memory allocated per GPU | 51.0 → 65.91 GiB (reserved 62.15 → 73.76 GiB) |
| Gate 2 | 24 of 100 tensors bitwise identical, 76 not: not bitwise, so gate 3 decides |
| Gate 3 | seed 0, 7 endpoints, all within 3σ (largest: top-1% update at step 1, −1.81σ) |
| Frozen inputs | 56 checked at the start and the end, no mismatch |
| Evaluator SHA-256 | `5ab6e15ec97ba589419e4bff21b20c4ce0667a6fd6c20cf3960c46f175113180` |

The tree checked was a worktree of `ca3bcae` with one environment setting, `TRITON_PTXAS_PATH` (Triton's bundled ptxas
cannot target sm_103a). The same evaluator hash appears in the last acceptance runs before launch and in all three
final checks.

## What was changed for publication

Numbers and digests are unchanged. The machine's absolute paths were replaced by `$WORK` (work directory), `$ASSETS`
(environment, weights and data), `$RBA` (ResearchBoost-Agent checkout), `$TOOLS` and `$LOCAL`, and the GPU UUIDs by
`GPU-0` and `GPU-1`. In `prep/`, paths that were hard-coded are now variables that `prep/vars.sh` requires.

One judge file is affected: `task/timing_ref.json` held one path and the two GPU UUIDs. Its frozen hash was
`479703ff0c644c0ffe7bb0d1db7edf6184154e77678962636bfc6e6bea5ad170`; the published file's is
`918745ed23995a8efbdca6c44d4f408d55a0c4e8686e5154b5c5d2d464e4bd29`. `sha256sum -c judge.sha256` therefore reports
that file only; the other 48 match.

Not included: the run logs, the reference timing's raw runs, the formulation's acceptance runs (their verdicts are in
`prep/README.md`), the supervisor's notes, and the sandbox and model-access configuration.

## Rerunning the judge

The judge was written for the machine it ran on and has not been rerun elsewhere. Reference records, trajectories, σ
and the reference timing depend on the GPU and software; on other hardware, re-create them with the prep scripts
before judging a tree. In order (details in [`prep/README.md`](prep/README.md)):

1. Set `WORK`, `ASSETS` and `RBA` (see `prep/vars.sh`); `prep/install_env.sh` builds the environment in
   `$ASSETS/env` (Python 3.11, PyTorch 2.9.1+cu130 and upstream's pins).
2. `prep/fetch_assets.sh` and `prep/merge_sana_shards.py`: LLaVA-OneVision-0.5B and Sana-1.6B at pinned revisions,
   and the first 16 shards of [`pixparse/cc12m-wds`](https://huggingface.co/datasets/pixparse/cc12m-wds).
   `prep/build_cache.py` and `prep/check_cache.py` build the offline `datasets` cache the training run reads.
3. Lay out the workspace: this directory's `bench/`, `numerics/` and `task/`, and `targets/reference`, a clone of
   [facebookresearch/metaquery](https://github.com/facebookresearch/metaquery) at `a44e6e2`.
4. On new hardware, record the original again with `prep/formulate.sh`: the bitwise records twice, the loader digest,
   the reference timing and the six reference trajectories with their σ (`prep/freeze_traj.sh` redoes only the
   trajectories). Then run the acceptance tests (`prep/accept.sh`); each must give the verdict `prep/README.md`
   lists. These scripts ran inside ResearchBoost-Agent's sandbox through `prep/sb.sh`.
5. Judge a tree from the workspace root, with the environment's Python:

   ```bash
   python bench/bench.py check --tree <tree> --out <dir> --config <switch file>
   ```

   A switch file for sm_103 GPUs is `{"environment": {"TRITON_PTXAS_PATH": "/usr/local/cuda/bin/ptxas"}}`.
   `bench.py time` and `bench.py profile` take the same arguments.

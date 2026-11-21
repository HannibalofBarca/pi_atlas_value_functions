# ICKL job list (in order)

Status as of 2026-11-03. Each step runs only after the one above it, unless marked "independent".

## A. pi0.5 on the old ICL sort task (canonical format), independent of B and C
1. **Smoke test, job 21762299** (`ickl-smoke`): `pi05_icl_sort_canonical`, 1×H200, 300 steps. It measures step time,
   GPU memory and utilization, and whether the 16-CPU data loader keeps up. *Status: queued; the GPU quota is held by
   LMIS jobs.*
2. **Full training, job 21763430** (`ickl-train-canonical`): `pi05_icl_sort_canonical`, exp `canonical_v1`, 20k steps,
   batch 64, seed 0, 1×H200, 16 CPU, 48 h, no wandb. Starts when 21762299 succeeds; sizing is re-checked against the
   smoke results, and it gets cancelled/resized if they say so.
   *Status: queued (dependency).*

## B. Subtasks for Pi-Atlas_Sanity_Check_Dataset (the new dataset)
3. FLORA on the 200 right-arm episodes without subtasks (`cvpr_annotations/models/flora/atlas/`, run
   `runs/flora_atlas/`), as a dependency chain:
   - 3a. build jobs: CPU, cut episodes over 120 s
   - 3b. TempSeg-9B: 1×L40S
   - 3c. Captioner-27B with the task prompts: 1×H200
   - 3d. stitch + pass 1: CPU
   Jobs: build 21763425 → tempseg 21763426 → caption 21763427 → pass1 21763428. *Status: queued.*
   *Status: done (200/200 episodes, 707 → 684 segments after pass 1).*
4. **Job 21763429**: Qwen3.5-27B step-3 flagger (`flag_subtasks.py`, unchanged) on the FLORA pass-1 subtasks from step 3: 1×H200.
   *Status: done: 80 flags on 63/200 episodes (`runs/flora_atlas/flag/qwen27b/flags.jsonl`).*
5. You review the flags.
   - The eggplant laps (199 episodes) keep their recorded labels. A flagging pass on them alone was prepared
     (`ickl/slurm/flag_atlas_laps.sh`) but is shelved: text-only, it can only catch order problems.

## C. Models on Pi-Atlas (after B)
6. Data config in the teammates' `pi05_sanity_subtasks` format: 21-dim joints, absolute, with their norm stats.
   Camera-valid image masks, valid chunk-start ranges, their 28 held-out and 5 excluded episodes. Subtask per frame
   from step 5 (right-arm episodes) and from the lap labels (eggplant laps).
   *Status: code done and checked on CPU (job 21782645): `pi05_atlas` config, `atlas_policy.py`, sample-index loader
   hook, `ickl/tools/atlas_index.py` (index builder), `ickl/tools/check_atlas.py`. Dry-run indices in
   `$ICKL_STORE/atlas/dryrun/`.
   *Current index (user, "use human annotated for now"): the eggplant laps only, recorded subtask labels verbatim,
   skill-balanced; `$ICKL_STORE/atlas/index_{train,holdout,summary}.*` (179 train / 18 holdout episodes, 6 prompts,
   79,361 train chunk starts). FLORA subtasks for the 200 right-arm episodes are not used for now.*
7. KI pi0.5 subtask model: the subtask is generated at inference.
8. RECAP-style separate value function, value only: (a) terminal reward, (b) subtask-progress dense targets. All 399
   episodes are successes, so (a) is time-to-go only.
   *Status (2026-11-05): code done and CPU-checked (job 21943332): `models/pi_value.py`, configs
   `pi05_atlas_value_{terminal,dense}`, targets `ickl/tools/atlas_value_index.py` -> `$ICKL_STORE/atlas/value_*`
   (dense: FLORA pass-1 right-arm + chained laps), frame cache (job 21943331, 114 GB). Smoke 21946194 (300 steps,
   any A100/H100/H200 on tandon_priority) -> full runs 21946312 (dense) and 21946313 (terminal), exp `v1`, 10k steps,
   `--requeue` with resume (`ickl/slurm/train.sh`). User: run both without a further go; cancel if smoke util is low.*
   *Done (2026-11-05): smoke OOM'd on 1×H100 -> both runs on 2 GPUs with FSDP (batch 64). Terminal 21952501 (2×H100,
   4h18m, loss 6.45 -> 0.64), dense 21952497 (2×A100, ~9h20m, loss 6.24 -> 0.75). Final checkpoints
   `checkpoints/pi05_atlas_value_{terminal,dense}/v1/9999`; holdout evals `$ICKL_STORE/eval/value_v1/`
   (terminal MAE 0.067 / Pearson 0.77; dense MAE 0.099 / Pearson 0.69; laps 0.86, chili-on-plate 0.49). Holdout
   plateaued by ~3-6k steps while train loss kept falling. Main error: start/end frames confused (episodes include a
   reset; laps end where they start).*
9. Insulated value head on the VLA backbone, same recipe.

## Shelved
- Our own EE-format norm stats (job 21755524, cancelled): `pi05_icl_sort` waits for "ours later".

## D. v2 value functions + Pi-Atlas VLA (user, 2026-11-06)
10. v2 recipe (user): subtask conditioning in every case: prompt "<task>. Subtask: <current subtask>"
    (`atlas_value_index.py --prompt subtask`; gap -> next subtask, reset tail -> last subtask). 5% wrong-subtask
    negatives on the fly (another subtask of the same trajectory, target -1 = failure; `DataConfig.wrong_label_p`).
    Targets: terminal, dense (gamma 1), dcost = discounted subtask cost, gamma 0.995:
    -(1/N) * sum over unfinished subtasks of (1 - gamma^(frames until it ends)).
    Index `$ICKL_STORE/atlas/value_v2s_*` (targets identical to v1 for terminal/dense). Configs
    `pi05_atlas_value2_{terminal,dense,dcost}`, exp `v2`, 2 GPUs FSDP as v1. Eval: clean labels + `wrong` pass.
11. pi05_atlas VLA policy (teammates' recipe, laps only, subtask prompts), now reading the frame cache.

# Pi-Atlas

pi0.5 value functions and VLAs on the YOR robot's Pi-Atlas data: RECAP-style value models, and pi0.5 with
knowledge insulation (KI). Built on a fork of [openpi](https://github.com/Physical-Intelligence/openpi) (upstream
`215abfb`). Branch `pi-atlas`; the earlier ICL sort-task work is on branch `icl-sort`.

Renamed 2026-11-21: repo `~/git/icl_knowledge_insulation` → `~/git/pi_atlas`, store
`/scratch/as20424/projects/icl_knowledge_insulation` → `/scratch/as20424/projects/pi_atlas`, `ickl/` → `pi_atlas/`,
`ICKL_*` → `PI_ATLAS_*`, job prefix `ickl-` → `pi_atlas-`, KI names `pi_vki*` / `pi05_vki_*` → `pi_atlas_KI*` /
`pi05_atlas_KI*`. Slurm logs from before the rename keep their old names.

## Where things are

| Path | What |
| --- | --- |
| `pi_atlas/env/common.sh` | Sourced by every script: `PI_ATLAS_ROOT`, `PI_ATLAS_STORE`, `PI_ATLAS_VENV`, HF/openpi caches |
| `pi_atlas/env/build_venv.sh` | Builds the venv from `uv.lock` (headless OpenCV swap only); refuses an existing path |
| `pi_atlas/slurm/` | `submit.sh` (default account tandon_priority, which cannot reach the reserved node), `train.sh` (resumes), `smoke_train.sh`, `eval_value.sh`, `eval_value_pack.sh`, `frame_cache.sh` |
| `pi_atlas/tools/` | Index builders, CPU dry-run checks, evals, dashboard exporters (below) |
| `pi_atlas/hf/` | Dataset download scripts; HF upload of the VFE visual models |
| `pi_atlas/JOBS.md` | Job log up to 2026-11-06 |
| `src/openpi/models/pi_value.py` | RECAP-style value function: PaliGemma backbone + value token + 201-bin head |
| `src/openpi/models/pi_atlas_KI.py` | Backbone-only KI model: subtask text → value slot → FAST action tokens |
| `src/openpi/models/pi_atlas_KI_vla.py` | Full KI VLA: the backbone above + flow-matching action expert; `ki_stop_gradient` on/off |
| `src/openpi/policies/atlas_policy.py` | Old Pi-Atlas_Sanity_Check_Dataset format (teammates' 21-dim joints) |
| `src/openpi/policies/atlas_baseline_policy.py` | Pi-Atlas-Full format, KI tokenization |
| `src/openpi/training/config.py` | All `pi05_atlas*`, `pi05_recap_*`, `pi05_atlas_KI*` configs (data configs `LeRobotAtlas*`) |
| `src/openpi/models/{gemma,pi0,model}.py`, `training/{data_loader,weight_loaders}.py` | Small patches: KI stop-gradient, sample index / frame-cache loading |

Store, `/scratch/as20424/projects/pi_atlas`:

| Path | What |
| --- | --- |
| `lerobot/adityx23/Pi-Atlas-Full` | Current dataset (@d852ba6, 3201 eps, incl. depth + native) |
| `lerobot/adityx23/Pi-Atlas_Sanity_Check_Dataset` | Old 399-episode set (v1–v3 value runs) |
| `atlas_full/` | Pi-Atlas-Full indexes: `vki_{train,holdout_old,holdout_new}.npz`, `vki_st_*.npz`, `old_to_new.json` |
| `atlas/`, `atlas_baseline/` | Indexes for the old set and for the deleted baseline dataset |
| `frame_cache/` | Decoded frames per episode (training reads these, not the videos) |
| `assets/pi05_atlas`, `assets/pi05_atlas_KI` | Norm stats (old set; Pi-Atlas-Full, shared by the KI and RECAP-full runs) |
| `checkpoints/<config>/<exp>/<step>` | Training runs |
| `eval/` | `vki_full` (KI + RECAP-full evals), `vki_st` (per-subtask terminal runs), `value_v*` (old set); `*_dash` = dashboard data |
| `openpi_data/` | pi05_base weights |

## Runs

| Config | Model | Target | Data | Status |
| --- | --- | --- | --- | --- |
| `pi05_atlas` | pi0.5 VLA (teammates' recipe, laps, subtask prompts) | actions | old set | done (14999) |
| `pi05_atlas_value_{terminal,dense}` | pi_value | v1, task prompt | old set | done |
| `pi05_atlas_value2_{terminal,dense,dcost}` | pi_value | v2, task + subtask prompt, 5% wrong-subtask negatives | old set | done |
| `pi05_atlas_value3_{terminal,dense}` | pi_value | v3, spatial targets | old set | done |
| `pi05_recap_full_terminal` | pi_value | terminal | Pi-Atlas-Full | done (9999) |
| `pi05_recap_full_dense` | pi_value | dense | Pi-Atlas-Full | stopped at 4000 (resumable) |
| `pi05_recap_term_st{,_h30,_h30_bellman,_critic}` | pi_value | per-subtask terminal | Pi-Atlas-Full | trained to 9999; evals in `eval/vki_st` |
| `pi05_atlas_KI` | pi_atlas_KI | subtask + value + FAST | Pi-Atlas-Full | smoke only |
| `pi05_atlas_KI_vla_{ki,noki}` | pi_atlas_KI_vla | subtask + value + FAST + flow | Pi-Atlas-Full | done (9999) |

Weights (public): [Hannibal52Barca/Pi_atlas_RECAP](https://huggingface.co/Hannibal52Barca/Pi_atlas_RECAP) (the six Pi-Atlas-Full `pi05_recap_*` runs) and
[Hannibal52Barca/Pi_atlas_KI](https://huggingface.co/Hannibal52Barca/Pi_atlas_KI) (`pi05_atlas_KI_vla_{ki,noki}`); uploaded by `pi_atlas/hf/upload_pi_atlas_models.sh`.

Results pages (private): [Pi-Atlas Value Functions](https://claude.ai/artifact/7W4itRMH6YvBJTmAa1ePEz) (old set),
[VKI value curves](https://claude.ai/artifact/NXib14H3rzZMjYESkaCfva) (Pi-Atlas-Full), and
[Term-ST vs Bellman](https://claude.ai/artifact/L5oa2DjmJZeXqycXm6Yk3i). They were made before the rename and
still show the old `pi05_vki_*` names.

## Common commands

Run everything from the repo root, on compute nodes only.

```bash
# CPU dry run before any GPU job
pi_atlas/slurm/submit.sh check-vla -c 8 --mem=64G -t 1:00:00 -- $PI_ATLAS_VENV/bin/python pi_atlas/tools/check_vki_vla.py
# Training (2 GPUs, FSDP 2; resumes from the latest checkpoint)
pi_atlas/slurm/submit.sh train-<name> --gres=gpu:2 --constraint="h100|h200" -c 16 --mem=160G -t 12:00:00 --requeue \
    -- bash pi_atlas/slurm/train.sh <config> <exp>
# Value eval of one checkpoint
pi_atlas/slurm/submit.sh eval-<name> --gres=gpu:1 -c 16 --mem=128G -t 8:00:00 \
    -- bash pi_atlas/slurm/eval_value.sh <config> $PI_ATLAS_STORE/checkpoints/<config>/<exp>/<step> $PI_ATLAS_STORE/eval/<out>
```

`source pi_atlas/env/common.sh` first so `$PI_ATLAS_VENV` is set. Check each script's header for its exact
arguments.

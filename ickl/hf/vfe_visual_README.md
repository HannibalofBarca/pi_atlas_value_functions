# pi_atlas_VFE_visual

Subtask-conditioned value function estimators (VFE) for the Pi-Atlas sanity-check
dataset (adityx23/Pi-Atlas_Sanity_Check_Dataset). Single frame, visual input, no history.
PaliGemma backbone initialised from pi05_base + value token, 201-bin value head.
Prompt: `<task>. Subtask: <subtask>`; 5% wrong-subtask negatives (target -1).
10k steps, batch 64, seed 0. Orbax/openpi checkpoint at step 9999
(params + norm-stats assets; optimizer state omitted).

- `value2_terminal/`: config `pi05_atlas_value2_terminal`, terminal-reward value.
  Holdout: MAE 0.094, Pearson 0.70, Spearman 0.80; mean per-trajectory
  Spearman(pred, time) 0.80 (0.05 when given a wrong subtask).
- `value2_dense/`: config `pi05_atlas_value2_dense`, dense progress value.
  Holdout eval pending.

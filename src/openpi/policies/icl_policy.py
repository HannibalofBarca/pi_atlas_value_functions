"""Inputs/outputs for the ICL bimanual robot (robot_type "yor"), end-effector space.

Data: Hannibal52Barca/icl-dataset-end-effector-space (adityx23/icl-dataset + observation.{left,right}_ee, the FK of
the joint encoders). Poses are stored as (qw qx qy qz x y z); everything here uses 6D rotation (first two columns of
the rotation matrix, Zhou et al. 2019) + xyz = 9 per arm.

Cameras: zed = main view, fish0 = left wrist, fish1 = right wrist.

State (20): left measured pose (9), right measured pose (9), previous gripper command (2).
    No measured gripper exists; the gripper part is action.gripper at t-1 (t=0 uses frame 0).
Actions (20) for k = 0..H-1, relative to the previous *commanded* pose (action.*_ee at t-1; t=0 uses frame 0):
    per arm  6D(R_cmd[t+k] @ R_cmd[t-1]^T) (world-frame rotation delta), xyz_cmd[t+k] - xyz_cmd[t-1];
    gripper  absolute command at t+k.
    The commanded poses sit in a per-episode frame offset from the FK frame; a delta against the previous command
    cancels it. At deployment, rebuild absolute targets with `delta_to_absolute` from the last command sent.
base_vel and lift_cmd are not predicted.
"""

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

# Loaded by LeRobot as sequences starting one frame before t (DataConfig.action_sequence_start = -1).
ACTION_KEYS = ("action.left_ee", "action.right_ee", "action.gripper")
STATE_DIM = 20
ACTION_DIM = 20


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """(..., 4) quaternion (w, x, y, z) -> (..., 3, 3) rotation matrix. Sign of q does not matter."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    r = np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    )  # fmt: skip
    return r.reshape(*q.shape[:-1], 3, 3)


def rotmat_to_6d(r: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 6): first column then second column."""
    return np.concatenate([r[..., :, 0], r[..., :, 1]], axis=-1)


def rot6d_to_rotmat(d: np.ndarray) -> np.ndarray:
    """(..., 6) -> (..., 3, 3) by Gram-Schmidt (inverse of rotmat_to_6d for valid inputs)."""
    d = np.asarray(d, dtype=np.float64)
    a1, a2 = d[..., :3], d[..., 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    a2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 / np.linalg.norm(a2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def pose7_to_pose9(p: np.ndarray) -> np.ndarray:
    """(..., 7) (qw qx qy qz x y z) -> (..., 9) (6D rotation, xyz)."""
    p = np.asarray(p)
    return np.concatenate([rotmat_to_6d(quat_wxyz_to_rotmat(p[..., :4])), p[..., 4:7]], axis=-1)


def pose_delta(ref7: np.ndarray, seq7: np.ndarray) -> np.ndarray:
    """ref (7,), seq (H, 7) -> (H, 9): 6D(R_seq @ R_ref^T), xyz_seq - xyz_ref."""
    r_ref = quat_wxyz_to_rotmat(ref7[:4])
    r_seq = quat_wxyz_to_rotmat(seq7[:, :4])
    return np.concatenate([rotmat_to_6d(r_seq @ r_ref.T), seq7[:, 4:7] - ref7[4:7]], axis=-1)


def delta_to_absolute(actions: np.ndarray, ref_left_ee: np.ndarray, ref_right_ee: np.ndarray) -> dict:
    """Deployment helper: (H, 20) policy actions + last commanded poses (7 each, qw qx qy qz x y z) ->
    absolute rotation matrices, positions and gripper commands per arm."""
    out = {}
    for name, ref, sl in (("left", ref_left_ee, slice(0, 9)), ("right", ref_right_ee, slice(9, 18))):
        a = np.asarray(actions)[:, sl]
        out[f"{name}_rot"] = rot6d_to_rotmat(a[:, :6]) @ quat_wxyz_to_rotmat(ref[:4])
        out[f"{name}_xyz"] = a[:, 6:9] + np.asarray(ref[4:7])
    out["gripper"] = np.asarray(actions)[:, 18:20]
    return out


def make_icl_example() -> dict:
    """Random input example in the format the policy server receives."""
    q = np.random.randn(4)
    pose = np.concatenate([q / np.linalg.norm(q), np.random.rand(3)]).astype(np.float32)
    return {
        "observation/left_ee": pose,
        "observation/right_ee": pose.copy(),
        "observation/gripper_cmd": np.random.rand(2).astype(np.float32),
        "observation/zed": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation/fish0": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation/fish1": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "prompt": "sort the items into their containers",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class IclDeltaActions(transforms.DataTransformFn):
    """Training only. Takes the per-key sequences of H+1 frames (t-1 .. t+H-1) and produces
    "observation/gripper_cmd" (gripper at t-1) and "actions" [H, 20] (deltas vs the command at t-1, gripper absolute)."""

    def __call__(self, data: dict) -> dict:
        if not all(k in data for k in ACTION_KEYS):
            return data
        data = dict(data)
        left, right, grip = (np.asarray(data.pop(k), dtype=np.float64) for k in ACTION_KEYS)
        data["observation/gripper_cmd"] = grip[0].astype(np.float32)
        data["actions"] = np.concatenate(
            [pose_delta(left[0], left[1:]), pose_delta(right[0], right[1:]), grip[1:]], axis=-1
        ).astype(np.float32)
        return data


@dataclasses.dataclass(frozen=True)
class IclInputs(transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        state = np.concatenate(
            [
                pose7_to_pose9(data["observation/left_ee"]),
                pose7_to_pose9(data["observation/right_ee"]),
                np.asarray(data["observation/gripper_cmd"]),
            ]
        ).astype(np.float32)
        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": _parse_image(data["observation/zed"]),
                "left_wrist_0_rgb": _parse_image(data["observation/fish0"]),
                "right_wrist_0_rgb": _parse_image(data["observation/fish1"]),
            },
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.True_},
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class IclOutputs(transforms.DataTransformFn):
    """Returns the 20-dim delta actions; convert with `delta_to_absolute` on the robot side."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :ACTION_DIM])}


# ---------------------------------------------------------------------------------------------------------------------
# "Canonical" format (teammates' yor_icl_pi05_canonical_extended, stats lair-nyu/victr-norm-stats), reconstructed from
# their norm stats: 6D = first two ROWS of R.
#   state (18)   per arm: FK xyz, rows6(R_fk)                                   [left 0:9, right 9:18]
#   actions (20) per arm: anchored_cmd_xyz[t+k] - fk_xyz[t], rows6(R_cmd[t+k]), gripper[t+k]   [left 0:10, right 10:20]
#   anchored_cmd_xyz = cmd_xyz + (fk_xyz[0] - cmd_xyz[0]) per episode/arm (translation only; removes the per-episode
#   command-frame offset). The Δxyz reference (anchored vs command-relative) could not be pinned from stats alone.
# ---------------------------------------------------------------------------------------------------------------------
CANON_STATE_DIM = 18
CANON_ACTION_DIM = 20


def rotmat_to_rows6(r: np.ndarray) -> np.ndarray:
    return np.concatenate([r[..., 0, :], r[..., 1, :]], axis=-1)


def canon_pose(p7: np.ndarray) -> np.ndarray:
    """(..., 7) (qw qx qy qz x y z) -> (..., 9) (xyz, rows6)."""
    p7 = np.asarray(p7)
    return np.concatenate([p7[..., 4:7], rotmat_to_rows6(quat_wxyz_to_rotmat(p7[..., :4]))], axis=-1)


def episode_xyz_offsets(data_dir: str, episodes) -> dict[int, np.ndarray]:
    """Per episode: (2, 3) = fk_xyz[0] - cmd_xyz[0] for (left, right), read from the episode parquet's first row."""
    import glob

    import pandas as pd

    out = {}
    for ep in episodes:
        (f,) = glob.glob(f"{data_dir}/chunk-*/episode_{ep:06d}.parquet")
        row = pd.read_parquet(f).iloc[0]
        out[int(ep)] = np.stack(
            [np.asarray(row[f"observation.{a}_ee"])[4:7] - np.asarray(row[f"action.{a}_ee"])[4:7] for a in ("left", "right")]
        ).astype(np.float64)
    return out


@dataclasses.dataclass(frozen=True)
class IclCanonicalActions(transforms.DataTransformFn):
    """Training only: per-key action sequences (H frames from t) + FK obs at t -> "actions" [H, 20] canonical."""

    xyz_offsets: dict  # episode_index -> (2, 3)

    def __call__(self, data: dict) -> dict:
        if not all(k in data for k in ACTION_KEYS):
            return data
        data = dict(data)
        left, right, grip = (np.asarray(data.pop(k), dtype=np.float64) for k in ACTION_KEYS)
        off = self.xyz_offsets[int(np.asarray(data.pop("episode_index")))]
        parts = []
        for i, (cmd, obs) in enumerate(((left, data["observation/left_ee"]), (right, data["observation/right_ee"]))):
            dxyz = cmd[:, 4:7] + off[i] - np.asarray(obs, dtype=np.float64)[4:7]
            parts += [dxyz, rotmat_to_rows6(quat_wxyz_to_rotmat(cmd[:, :4])), grip[:, i : i + 1]]
        data["actions"] = np.concatenate(parts, axis=-1).astype(np.float32)
        return data


@dataclasses.dataclass(frozen=True)
class IclCanonicalInputs(transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        state = np.concatenate([canon_pose(data["observation/left_ee"]), canon_pose(data["observation/right_ee"])])
        inputs = {
            "state": state.astype(np.float32),
            "image": {
                "base_0_rgb": _parse_image(data["observation/zed"]),
                "left_wrist_0_rgb": _parse_image(data["observation/fish0"]),
                "right_wrist_0_rgb": _parse_image(data["observation/fish1"]),
            },
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.True_},
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class IclCanonicalOutputs(transforms.DataTransformFn):
    """Returns the 20-dim canonical actions. On the robot: target_xyz = fk_xyz[t] + dxyz (FK frame; subtract the
    episode's frame-0 offset fk0 - cmd0 to get the command frame), R = rows6 -> Gram-Schmidt rows."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :CANON_ACTION_DIM])}

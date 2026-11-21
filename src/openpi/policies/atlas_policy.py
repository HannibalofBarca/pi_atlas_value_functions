"""YOR robot, adityx23/Pi-Atlas_Sanity_Check_Dataset, in the teammates' pi05_sanity_subtasks format
(lair-nyu/pi05_sanity_subtasks-step14999 model card):

- images: base_0_rgb = zed_left_color, left/right wrist = left/right_gripper_color. Stale/missing frames are stored
  black with annotation.camera_valid.<cam> = false; that flag is the image mask.
- state: observation.state, 21-dim absolute (joints 7+7, grippers 2, neck yaw/pitch 2, base vx/vy/wz 3).
- actions: 50-step chunks of `action`, 21-dim absolute (joints 7+7, right gripper, base vx/vy/wz, lift dir, neck 2).
- prompt: the subtask at the chunk start, supplied per sample by the Atlas sample index (see data_loader).
"""

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

ACTION_DIM = 21
CAMERAS = {
    "base_0_rgb": "zed_left_color",
    "left_wrist_0_rgb": "left_gripper_color",
    "right_wrist_0_rgb": "right_gripper_color",
}


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


def repack_keys(value: bool = False, target: bool = False) -> dict[str, str]:
    """value=True: value-function samples (no action chunk; the target comes as "value"). target=True: the sample's
    spatial target [x, y, z, valid] (data_loader.SampleIndexDataset) for the value model's target token."""
    keys = {"observation/state": "observation.state", "prompt": "prompt"}
    keys.update({"value": "value"} if value else {"actions": "action"})
    if target:
        keys["target"] = "target"
    for cam in CAMERAS.values():
        keys[f"observation/{cam}"] = f"observation.images.{cam}"
        keys[f"observation/{cam}_valid"] = f"annotation.camera_valid.{cam}"
    return keys


@dataclasses.dataclass(frozen=True)
class AtlasInputs(transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        inputs = {
            "state": np.asarray(data["observation/state"], dtype=np.float32),
            "image": {k: _parse_image(data[f"observation/{cam}"]) for k, cam in CAMERAS.items()},
            # At inference, a missing validity flag means the camera frame is fresh.
            "image_mask": {
                k: np.bool_(np.asarray(data.get(f"observation/{cam}_valid", True)).reshape(-1)[0])
                for k, cam in CAMERAS.items()
            },
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        if "value" in data:
            inputs["value"] = np.asarray(data["value"], dtype=np.float32)
        if "target" in data:
            inputs["target"] = np.asarray(data["target"], dtype=np.float32)
        return inputs


@dataclasses.dataclass(frozen=True)
class ValueAsActions(transforms.DataTransformFn):
    """Value-function training: after normalization (so the target is not normalized), carry the scalar target in the
    actions slot as [1, 1]; PadStatesAndActions pads it to [1, action_dim] (pi_value.py reads [..., 0, 0])."""

    def __call__(self, data: dict) -> dict:
        if "value" not in data:
            return data
        data = dict(data)
        data["actions"] = np.asarray(data.pop("value"), dtype=np.float32).reshape(1, 1)
        return data


@dataclasses.dataclass(frozen=True)
class AtlasOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :ACTION_DIM])}

"""Cache the "pi-atlas eval comparison" robot rollouts ($PI_ATLAS_STORE/eval_comparison_20261203) for offline
completion / failure detectors: per attempt, the three cameras at the model resolution and, per video frame, the
robot state, who was in control, the subtask segment, the prompt and the spatial target.

    python pi_atlas/tools/rollout_cache.py SRC_DIR OUT_DIR [GROUP ...]
      -> OUT_DIR/<group>/<attempt_id>/{zed_left,left_gripper,right_gripper}.npy  [n, 224, 224, 3] uint8
         OUT_DIR/<group>/<attempt_id>/meta.npz, segments.json;  OUT_DIR/<group>/attempts.json

Groups (one policy + one high-level planner each; never pooled): pi_atlas_full_j22-step49999, serf_final,
pi05_baseline_j22_lift-step39999 (chain systems: the operator advances subtasks), dynamem_vla_pi05_full_j22-step49999,
bumble_vla_pi05_full_j22-step49999 (planner systems: skills). Attempts without video are skipped (listed in
attempts.json).

Frames: video frame i (frames.jsonl line i, its wall time) resized with openpi's resize_with_pad to 224x224, exactly as
transforms.ResizeImages / frame_cache.py. Videos are ~10 fps (training data: 30 fps); consumers select by time.

meta.npz, per frame: time (s since the attempt start), state [n, 21] (the training auxiliary.state_21 layout = the
logged j22 state[:21], lift height dropped; planner systems log no state: the commanded legacy-21 action mapped onto it,
left gripper NaN, state_proxy True), owner (0 policy / planner, 1 teleop), seg (segment id or -1), target [n, 3]
(robot base frame, m; NaN where none: only pi_atlas logs targets).

segments.json, per segment: id, kind (chain | nav | manip), step, subtask (training-vocabulary prompt for the value
models), subtask_nl (natural language for the VLM judges), task (the chain / planner task), start, end (s), end_by
(next = operator pressed next, attempt_end, skill_end), verdict (operator's per-subtask verdict, chain systems; planner
systems: the chain subtask's verdict the skill belongs to), skill_success (planner systems), interventions [[start,
end, reason]] (s; teleop takeovers inside the segment, end = segment end if still running; reason "ongoing" =
teleop already active when the attempt started, "teleop" = a takeover), failure_marks [s].
"""
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import av
import jax
import numpy as np

from openpi.shared import image_tools

CAMS = ("zed_left", "left_gripper", "right_gripper")
CHAIN = ("pi_atlas_full_j22-step49999", "serf_final", "pi05_baseline_j22_lift-step39999")
PLANNER = ("dynamem_vla_pi05_full_j22-step49999", "bumble_vla_pi05_full_j22-step49999")
resize = jax.jit(lambda x: image_tools.resize_with_pad(x, 224, 224))


def decode(path: Path, n: int) -> np.ndarray:
    out = np.zeros((n, 224, 224, 3), np.uint8)
    buf, i = [], 0
    for fr in av.open(str(path)).decode(video=0):
        buf.append(fr.to_ndarray(format="rgb24"))
        if len(buf) == 64:
            out[i:i + 64] = np.asarray(resize(np.stack(buf)))[: n - i]
            i, buf = i + 64, []
        if i >= n:
            break
    if buf and i < n:
        k = min(len(buf), n - i)
        out[i:i + k] = np.asarray(resize(np.stack(buf[:k])))
        i += k
    if i < n:  # fewer decoded frames than logged: repeat the last
        out[i:] = out[i - 1]
        print(f"  {path.name}: {i} decoded < {n} logged frames", flush=True)
    return out


def nav_prompt(obj: str) -> str:
    """Training-vocabulary go-to prompt for a planner navigation leg toward `obj` (the object to pick or the place)."""
    o = obj.lower()
    if "plate" in o:
        return "go to the plate"
    if "fridge" in o:
        return "go to the kitchen fridge"
    if "basket" in o:
        return "go to the basket in the workshop"
    if "drawer" in o:
        return "go to the drawer"
    return "go to the table"  # objects to pick lie on a table


def intervals(events, t0, start, end):
    """Teleop takeovers [s, e] overlapping [start, end) (relative s), clipped; failure marks inside."""
    iv, cur = [], None
    for e in sorted(events, key=lambda e: e["time"]):
        t = e["time"] - t0
        if e["kind"] == "intervention_start" and cur is None:
            cur = (t, e.get("reason"))
        elif e["kind"] == "intervention_end" and cur is not None:
            iv.append([cur[0], t, cur[1]])
            cur = None
    if cur is not None:
        iv.append([cur[0], float("inf"), cur[1]])
    iv = [[max(s, start), min(e, end), r] for s, e, r in iv if e > start and s < end]
    marks = [e["time"] - t0 for e in events if e["kind"] == "failure" and start <= e["time"] - t0 < end]
    return iv, marks


def chain_segments(att, ticks, t0, t_end):
    events = att["events"]
    starts = sorted([e for e in events if e["kind"] == "subtask_start"], key=lambda e: e["time"])
    chunks = [r for r in ticks if r.get("type") == "chunk"]
    segs = []
    for j, st in enumerate(starts):
        s = st["time"] - t0
        e = (starts[j + 1]["time"] - t0) if j + 1 < len(starts) else t_end
        sub = next((x for x in att["subtasks"] if x["step"] == st["step"]), {})
        iv, marks = intervals(events, t0, s, e)
        segs.append(dict(kind="chain", step=st["step"], subtask=st["task"], subtask_nl=st["task"], task=att["chain"],
                         start=s, end=e, end_by="next" if j + 1 < len(starts) else "attempt_end",
                         verdict=sub.get("verdict"), skill_success=None, interventions=iv, failure_marks=marks))
    return segs, chunks


def planner_segments(att, ticks, t0, t_end):
    """DynaMem: a pickup / place skill = navigation then the VLA (vla.s seconds at the end); BUMBLE: one segment per
    navigation / manipulation skill. Skill records are written at the skill's end (time, duration_s)."""
    events = [r for r in ticks if r.get("type") == "event"]
    chains = [r for r in ticks if r.get("type") == "attempt_start" and r.get("commands") and r["commands"][0][0] != "load_map"]
    task = chains[0]["task"] if chains else att["chain"]
    verdicts = [x.get("verdict") for x in att["subtasks"]]
    segs = []
    for r in ticks:
        if r.get("type") != "skill":
            continue
        end = r["time"] - t0
        dur = float(r.get("duration_s") or 0.0)
        name, ok = r["skill"], r.get("success")
        vla = r.get("vla") or {}
        if att["method"] == "dynamem":
            if name not in ("pickup", "place"):
                continue
            obj = r.get("args") or ""
            vs = min(float(vla.get("s") or 0.0), dur)
            prompt = vla.get("prompt") or (f"pick up the {obj}" if name == "pickup" else f"place the object on the {obj}")
            if dur - vs > 0.5:
                segs.append(dict(kind="nav", subtask=nav_prompt(obj), subtask_nl=f"go to the {obj}", start=end - dur,
                                 end=end - vs, skill=name))
            if vs > 0.5:
                segs.append(dict(kind="manip", subtask=prompt, subtask_nl=prompt, start=end - vs, end=end, skill=name))
            segs[-1]["skill_success"] = ok
        else:  # bumble
            if name == "selector" or dur <= 0.5:
                continue
            nl = r.get("subtask") or name
            nav = name.startswith("navigate")
            prompt = (r.get("vla_prompt") or (vla.get("prompt") if vla else None) or nl)
            segs.append(dict(kind="nav" if nav else "manip", subtask=nav_prompt(nl) if nav else prompt, subtask_nl=nl,
                             start=end - dur, end=end, skill=name, skill_success=ok))
    segs.sort(key=lambda s: s["start"])
    for j, s in enumerate(segs):
        s.setdefault("skill_success", None)
        iv, marks = intervals(events, t0, s["start"], s["end"])
        s.update(step=j, task=task, end_by="skill_end", verdict=verdicts[0] if len(verdicts) == 1 else None,
                 interventions=iv, failure_marks=marks)
    return segs, []


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    groups = sys.argv[3:] or list(CHAIN + PLANNER)
    atts = [json.loads(l) for l in open(src / "rollouts/rollouts.jsonl")]
    for g in groups:
        listing = []
        for att in atts:
            rel = att["recording_dir"].split("/rollouts/")[1]
            if rel.split("/")[0] != g:
                continue
            fdir = src / "rollout_frames" / rel
            if not (fdir / "video.json").exists():
                listing.append(dict(id=att["id"], rel=rel, cached=False, why="no video"))
                continue
            dst = out / g / att["id"]
            listing.append(dict(id=att["id"], rel=rel, cached=True, chain=att["chain"], outcome=att["outcome"],
                                n_subtasks=len(att["subtasks"])))
            if (dst / "segments.json").exists():
                continue
            dst.mkdir(parents=True, exist_ok=True)
            ticks = [json.loads(l) for l in open(src / "rollouts" / rel / "ticks.jsonl")]
            frames = [json.loads(l) for l in open(fdir / "frames.jsonl")]
            vid = json.load(open(fdir / "video.json"))
            t0 = att["start"]
            ft = np.array([f["time"] for f in frames]) - t0
            n = len(frames)
            for c in CAMS:
                info = vid["cameras"][f"{c}_color"]
                assert info["frames"] == n, (rel, c, info["frames"], n)
                if not (dst / f"{c}.npy").exists():  # re-runs only rebuild meta / segments
                    np.save(dst / f"{c}.npy", decode(fdir / "cameras" / info["file"], n))
            t_end = max(att["duration_s"], ft[-1] + 1e-3)
            if g in CHAIN:
                segs, chunks = chain_segments(att, ticks, t0, t_end)
            else:
                segs, chunks = planner_segments(att, ticks, t0, t_end)
            # Per frame: the latest tick at or before the frame.
            tk = [r for r in ticks if r.get("type") == "tick"]
            tt = np.array([r["time"] - t0 for r in tk])
            k = np.clip(np.searchsorted(tt, ft, side="right") - 1, 0, len(tk) - 1)
            state = np.full((n, 21), np.nan, np.float32)
            owner = np.zeros(n, np.int8)
            proxy = g in PLANNER
            for i, j in enumerate(k):
                r = tk[j]
                if not proxy and r.get("state"):
                    state[i] = np.asarray(r["state"][:21], np.float32)
                elif proxy and r.get("action") and len(r["action"]) == 21:
                    a = np.asarray(r["action"], np.float32)
                    # legacy-21 action: joints 14, right gripper, base vel 3, lift dir, neck yaw, pitch -> state_21:
                    # joints 14, grippers (left, right), neck yaw, pitch, base vel 3.
                    state[i, :14], state[i, 15], state[i, 16:18], state[i, 18:21] = a[:14], a[14], a[19:21], a[15:18]
                owner[i] = 1 if (r.get("owner") == "teleop" or r.get("intervening")) else 0
            target = np.full((n, 3), np.nan, np.float32)
            if chunks:
                ct = np.array([c["time"] - t0 for c in chunks])
                kc = np.searchsorted(ct, ft, side="right") - 1
                for i, j in enumerate(kc):
                    if j >= 0:
                        tg = (chunks[j].get("target") or {}).get("base")
                        if tg is not None:
                            target[i] = tg
            seg = np.full(n, -1, np.int32)
            for j, s in enumerate(segs):
                s["id"] = j
                seg[(ft >= s["start"]) & (ft < s["end"])] = j
            if chunks:  # a frame's target only if its latest chunk was for the frame's subtask
                csub = [c.get("task") for c in chunks]
                for i, j in enumerate(kc):
                    if j < 0 or seg[i] < 0 or csub[j] != segs[seg[i]]["subtask"]:
                        target[i] = np.nan
            np.savez(dst / "meta.npz", time=ft, state=state, owner=owner, seg=seg, target=target,
                     state_proxy=np.bool_(proxy))
            json.dump(segs, open(dst / "segments.json", "w"), indent=1, default=float)
            print(f"{g} {att['id']}: {n} frames, {len(segs)} segments", flush=True)
        (out / g).mkdir(parents=True, exist_ok=True)
        json.dump(listing, open(out / g / "attempts.json", "w"), indent=1)
        print(f"{g}: {sum(a['cached'] for a in listing)}/{len(listing)} attempts cached", flush=True)


if __name__ == "__main__":
    main()

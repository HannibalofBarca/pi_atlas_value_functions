"""VLM judges (Guardian, Qwen 3.8) on the cached eval-comparison rollouts (rollout_cache.py), called as they would run
online, asynchronously to the robot (rollout_calls.py): per subtask segment, a call at time t sees the segment's first
frame and the latest frame at or before t, from all three cameras; its verdict arrives at t + L (L = measured
single-call latency on this GPU); the next call starts when the previous one finishes (at most every JUDGE_PERIOD s).

    python pi_atlas/tools/eval_rollouts_judge.py guardian|qwen CACHE_DIR GROUP OUT_DIR
      -> OUT_DIR/<GROUP>/judge_<guardian|qwen>.npz

Both get the same call: Guardian's execution-verification prompt (three viewpoints, vanilla = answer + category, no
reasoning; examples/utils/prompts.py of Guardian-FailCot): front = zed_left, left = left_gripper, right = right_gripper,
images at the start of the subtask and now, the task and the subtask (natural language). Guardian:
paulpacaud/guardian-vanilla (InternVL3-8B fine-tune) through its own preprocessing (448 px, one tile per image of six,
as examples/guardian.py) and chat template, greedy. Qwen: Qwen3.8-27B (BF16, vLLM), thinking off, greedy.
Frames: native 640x360 JPEGs (rollout_jpeg.py).

Rows (one per call): att, seg, t_call, t_done, first, frame, answer (1 True = subtask done, 0 False, -1 unparsed),
category (str), raw (str). Also latency, period, atts.
Env: JUDGE_PERIOD (default 0 s: back to back), JUDGE_BATCH (default 32), JUDGE_MAXSEG (> 0: smoke test on this many
segments, writes *_DRY), JUDGE_DRY=1 (no model, 2 segments: full write path).
"""
import io
import base64
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import rollout_calls  # noqa: E402

GUARDIAN_REPO = Path(os.environ.get("GUARDIAN_REPO", Path.home() / "git/Guardian-FailCot"))
PERIOD = float(os.environ.get("JUDGE_PERIOD", "0"))
BATCH = int(os.environ.get("JUDGE_BATCH", "32"))
MAXSEG = int(os.environ.get("JUDGE_MAXSEG", "0"))
CAMS = ("zed_left", "left_gripper", "right_gripper")  # front, left, right


def prompts():
    sys.path.insert(0, str(GUARDIAN_REPO))
    from examples.utils.prompts import EXECUTION_IMAGE_PROMPTS, EXECUTION_INSTRUCTION
    return EXECUTION_IMAGE_PROMPTS["three_viewpoints"] + " " + EXECUTION_INSTRUCTION["vanilla"]


def parse(text):
    a = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.S)
    c = re.search(r"<category>\s*(.*?)\s*</category>", text, re.S)
    ans = -1
    if a:
        v = a.group(1).strip().lower()
        ans = 1 if v.startswith("true") else 0 if v.startswith("false") else -1
    return ans, (c.group(1).strip() if c else "")


class Guardian:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer
        sys.path.insert(0, str(GUARDIAN_REPO))
        from examples.utils.helpers import build_transform, dynamic_preprocess
        self.torch, self.dyn, self.tf = torch, dynamic_preprocess, build_transform(input_size=448)
        try:
            import flash_attn  # noqa: F401
            fa = True
        except ImportError:
            fa = False
        # The HF repo has weights only; the model code is the repo's bundled InternVL (as its eval / finetune code).
        from huggingface_hub import snapshot_download
        from InternVL.internvl_chat.internvl.conversation import get_conv_template
        from InternVL.internvl_chat.internvl.model.internvl_chat import InternVLChatModel
        path = snapshot_download(os.environ.get("GUARDIAN_MODEL", "paulpacaud/guardian-vanilla"))
        self.model = InternVLChatModel.from_pretrained(path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                                       use_flash_attn=fa).eval().cuda()
        self.get_conv_template = get_conv_template
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
        self.tok.padding_side = "left"
        self.ctx = self.tok.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.model.img_context_token_id = self.ctx
        t = self.get_conv_template(self.model.template)
        self.eos = self.tok.convert_tokens_to_ids(t.sep.strip())

    def __call__(self, batch):
        """batch: [(6 PIL images, prompt with 6 <image>)] -> raw answers. As examples/guardian.py: each image
        dynamic_preprocess'd with max_num = 6 // 6 = 1 tile of 448 px, one <img>...</img> block per image."""
        pix, queries = [], []
        for images, question in batch:
            n_list = []
            for im in images:
                tiles = self.dyn(im, image_size=448, use_thumbnail=self.model.config.use_thumbnail, max_num=1)
                pix += [self.tf(x) for x in tiles]
                n_list.append(len(tiles))
            t = self.get_conv_template(self.model.template)
            t.system_message = self.model.system_message
            t.append_message(t.roles[0], question)
            t.append_message(t.roles[1], None)
            q = t.get_prompt()
            for n in n_list:
                q = q.replace("<image>", "<img>" + "<IMG_CONTEXT>" * self.model.num_image_token * n + "</img>", 1)
            queries.append(q)
        torch = self.torch
        enc = self.tok(queries, return_tensors="pt", padding=True)
        with torch.no_grad():
            out = self.model.generate(pixel_values=torch.stack(pix).to(torch.bfloat16).cuda(),
                                      input_ids=enc["input_ids"].cuda(), attention_mask=enc["attention_mask"].cuda(),
                                      max_new_tokens=128, do_sample=False, num_beams=1, eos_token_id=self.eos)
        torch.cuda.synchronize()
        return self.tok.batch_decode(out, skip_special_tokens=True)


class Qwen:
    def __init__(self):
        from vllm import LLM, SamplingParams
        kw = dict(model=os.environ.get("QWEN_MODEL", "/scratch/as20424/models/qwen3.8-27b"), tensor_parallel_size=1,
                  max_model_len=16384, max_num_seqs=64, limit_mm_per_prompt={"image": 6},
                  gpu_memory_utilization=0.9, trust_remote_code=True)
        try:  # hybrid Gated-DeltaNet: avoid the FlashInfer JIT prefill (needs nvcc)
            self.llm = LLM(**kw, gdn_prefill_backend="triton")
        except TypeError:
            self.llm = LLM(**kw)
        # Output constrained to Guardian's vanilla format (its exact answer / category strings, from its prompt): unconstrained,
        # Qwen writes prose and rarely reaches the tags. Same prompt and images as Guardian.
        from vllm.sampling_params import StructuredOutputsParams
        cats = re.findall(r"'([^']+)'", prompts().split("among: [")[1].split("]")[0])
        choice = [f"<answer> {a} </answer> <category> {c} </category>" for a in ("True", "False") for c in cats]
        self.sp = SamplingParams(temperature=0.0, max_tokens=128, structured_outputs=StructuredOutputsParams(choice=choice))
        self.kw = {"chat_template_kwargs": {"enable_thinking": False}}

    @staticmethod
    def b64(im):
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def __call__(self, batch):
        msgs = []
        for images, question in batch:
            parts = question.split("<image>")
            content = []
            for j, p in enumerate(parts):
                if p.strip():
                    content.append({"type": "text", "text": p})
                if j < len(images):
                    content.append({"type": "image_url", "image_url": {"url": self.b64(images[j])}})
            msgs.append([{"role": "user", "content": content}])
        outs = self.llm.chat(msgs, self.sp, use_tqdm=False, **self.kw)
        return [o.outputs[0].text for o in outs]


def load_frames(path: Path, want: set[int]) -> dict[int, Image.Image]:
    """Frames `want` from a <cam>_jpg.npz of rollout_jpeg.py (native 640x360)."""
    z = np.load(path)
    data, off = z["data"], z["offsets"]
    return {k: Image.open(io.BytesIO(data[off[k]:off[k + 1]].tobytes())).convert("RGB") for k in want}


def main():
    which, cache, group, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    dry = bool(os.environ.get("JUDGE_DRY"))
    (out / group).mkdir(parents=True, exist_ok=True)
    data = rollout_calls.load_group(cache, group)
    vids = {i: {c: cache / group / a / f"{c}_jpg.npz" for c in CAMS} for i, a, _, _ in data}
    template = prompts()
    if dry:
        judge = lambda batch: ["<answer> False </answer> <category> no progress </category>"] * len(batch)  # noqa: E731
    else:
        judge = Guardian() if which == "guardian" else Qwen()

    def question(i, s):
        task = s["task"]
        sub = s["subtask_nl"]
        task = re.sub(r"^[A-Z]\d+:\s*", "", task)  # protocol ids ("C1: ...") are not task text
        return template.replace("{TASK}", task.rstrip(".").lower()).replace("{SUBTASK}", sub)

    jobs = [(i, s) for i, _, _, segs in data for s in segs]
    if dry or MAXSEG:
        jobs = jobs[: MAXSEG or 2]

    # Latency: single calls on real frames of the first attempt with segments, alone on the GPU.
    i0 = jobs[0][0]
    cal = [(i, s, f0, f) for i, s in jobs if i == i0
           for _, _, f0, f in rollout_calls.schedule(data[i][2]["time"], s, 0.0, 5.0)][:9]
    fr = {c: load_frames(vids[i0][c], {x for _, _, f0, f in cal for x in (f0, f)}) for c in CAMS}
    samples = [([fr[c][f0] for c in CAMS] + [fr[c][f] for c in CAMS], question(i, s)) for i, s, f0, f in cal]
    latency = 0.0 if dry else rollout_calls.calibrate(judge, samples)
    print(f"{which} {group}: single-call latency {latency:.3f} s, period {PERIOD} s", flush=True)

    rows = {k: [] for k in ("att", "seg", "t_call", "t_done", "first", "frame", "answer", "category", "raw")}
    by_att = {}
    for i, s in jobs:
        by_att.setdefault(i, []).append(s)
    total = 0
    for i, segs in by_att.items():
        calls = [(s, tc, td, f0, f) for s in segs
                 for tc, td, f0, f in rollout_calls.schedule(data[i][2]["time"], s, latency, PERIOD)]
        want = {x for _, _, _, f0, f in calls for x in (f0, f)}
        fr = {c: load_frames(vids[i][c], want) for c in CAMS}
        for b in range(0, len(calls), BATCH):
            chunk = calls[b:b + BATCH]
            raw = judge([([fr[c][f0] for c in CAMS] + [fr[c][f] for c in CAMS], question(i, s))
                         for s, _, _, f0, f in chunk])
            for (s, tc, td, f0, f), r in zip(chunk, raw):
                ans, cat = parse(r)
                for k, v in (("att", i), ("seg", s["id"]), ("t_call", tc), ("t_done", td), ("first", f0),
                             ("frame", f), ("answer", ans), ("category", cat), ("raw", r)):
                    rows[k].append(v)
        total += len(calls)
        print(f"{which} {group} {data[i][1]}: {len(calls)} calls ({total} total)", flush=True)
    dst = out / group / f"judge_{which}{'_DRY' if dry or MAXSEG else ''}.npz"
    np.savez(dst, **{k: np.asarray(v) for k, v in rows.items()}, atts=np.array([a for _, a, _, _ in data]),
             latency=np.float32(latency), period=np.float32(PERIOD))
    print(f"wrote {dst}: {len(rows['att'])} calls; answers {np.unique(rows['answer'], return_counts=True)}", flush=True)


if __name__ == "__main__":
    main()

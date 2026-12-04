"""Caught / False / Latency for a binary online detector (first fire per window), at tolerances 3 and 5 s.
Completion: window = subtask segment; event = segment end (operator 'next' / skill end) for successful segments.
  fire = first True. Caught: tau-tol <= fire <= tau+tol. False: fire < tau-tol (successful) or any fire (failed).
Failure: window = a policy-controlled stretch (segment start or end of the previous intervention -> next 'teleop'
  takeover start, or segment end); event = the takeover. fire = first False.
  Caught: fire in [tau-tol, tau+tol]. False: fire < tau-tol, or any fire in a window that ends without a takeover.
Latency = median (fire - tau) over caught events (negative = before the event). Partials excluded from completion."""
import json, sys, numpy as np
R = "/scratch/as20424/projects/pi_atlas/eval_comparison_20261203"
G = ["pi_atlas_full_j22-step49999", "serf_final", "pi05_baseline_j22_lift-step39999", "dynamem_vla_pi05_full_j22-step49999", "bumble_vla_pi05_full_j22-step49999"]
name = sys.argv[1]
def first(td, fire, lo, hi):
    m = fire & (td >= lo) & (td < hi)
    return td[m][0] if m.any() else None
out = []
for g in G:
    z = np.load(f"{R}/results/{g}/{name}.npz")
    segs = {i: json.load(open(f"{R}/cache/{g}/{a}/segments.json")) for i, a in enumerate(z["atts"])}
    comp, fail = [], []  # (has_event, tau, fire)
    for i, ss in segs.items():
        for s in ss:
            m = (z["att"] == i) & (z["seg"] == s["id"])
            o = np.argsort(z["t_done"][m]); td, ans = z["t_done"][m][o], z["answer"][m][o]
            if not len(td): continue
            ok = s["verdict"] == "success" if s["kind"] == "chain" else s.get("skill_success") is True
            bad = s["verdict"] == "failure" if s["kind"] == "chain" else s.get("skill_success") is False
            if ok or bad:
                comp.append((ok, s["end"], first(td, ans == 1, s["start"], s["end"] + 5)))
            t0 = s["start"]
            for a, b, r in sorted(s["interventions"]):
                if r == "teleop" and a > t0:
                    fail.append((True, a, first(td, ans == 0, t0, a + 5)))
                t0 = max(t0, b)
            if t0 < s["end"]:
                fail.append((False, s["end"], first(td, ans == 0, t0, s["end"])))
    row = [g.split("_")[0], len([c for c in comp if c[0]]), len([f for f in fail if f[0]])]
    for ev in (comp, fail):
        for tol in (3, 5):
            pos = [(t, f) for e, t, f in ev if e]; neg = [(t, f) for e, t, f in ev if not e]
            caught = [f - t for t, f in pos if f is not None and abs(f - t) <= tol]
            false = sum(f is not None and f < t - tol for t, f in pos) + sum(f is not None for t, f in neg)
            row += [f"{len(caught)}/{len(pos)}", f"{false}/{len(ev)}"]
        e = np.array([f - t for e_, t, f in ev if e_ and f is not None])
        row += [f"{np.median(e):+.1f} / {np.mean(np.abs(e)):.1f} (n={len(e)})" if len(e) else "–"]
    out.append(row)
print(f"| system | succ segs | takeovers | " + " | ".join(f"{k} {c}" for k in ("C", "F") for c in [f"{x}@{t}" for t in (3, 5) for x in ("caught", "false")] + ["lat med/MAE"]) + " |")
for r in out: print("| " + " | ".join(map(str, r)) + " |")

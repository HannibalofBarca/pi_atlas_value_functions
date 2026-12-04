"""Caught / False / Latency tables on the eval-comparison rollouts for every result file present (and the rules, for
viz). Rules and thresholds = the holdout picks (RESULTS_spatialanno_2026-12-02.md), not tuned here.
Windows / scoring as eval_rollouts_metrics.py (completion: subtask, event = end of a successful subtask; failure: policy
stretch, event = 'teleop' takeover start). A rule's fire = first time its condition holds inside the window."""
import json, os, sys
import numpy as np

S = "/scratch/as20424/projects/pi_atlas"
R = f"{S}/eval_comparison_20261203"
G = {"Pi Atlas": "pi_atlas_full_j22-step49999", "SERF": "serf_final", "pi05 baseline": "pi05_baseline_j22_lift-step39999",
     "DynaMem": "dynamem_vla_pi05_full_j22-step49999", "BUMBLE": "bumble_vla_pi05_full_j22-step49999"}
VAL = {"term_st": "pi05_recap_sa_term_st", "Bellman": "pi05_recap_sa_term_st_h30_bellman",
       "hist8": "pi05_recap_sa_hist8_h30_bellman"}
PD = "pi05_recap_sa_pdone_td"
TOLS = (3, 5)

# V_cap p90 schedule per training prompt (seconds), as rv.py
L = f"{S}/lerobot/adityx23/pi-atlas-full-640p-spatialanno"
SKILL = {r["task"]: r["skill"] for r in map(json.loads, open(f"{L}/meta/tasks.jsonl"))}
names = [str(q) for q in np.load(f"{S}/atlas_spatial/sa_holdout_new.npz")["subtasks"]]
tr = np.load(f"{S}/atlas_spatial/sa_train.npz")
tk = tr["episode_index"].astype(np.int64) * 10_000_000 + tr["seg_end"].astype(np.int64)
u, fi = np.unique(tk, return_index=True)
st = np.full(len(u), 1 << 40); np.minimum.at(st, np.searchsorted(u, tk), tr["t"].astype(np.int64))
dur = (tr["seg_end"][fi].astype(np.int64) - st) / 30
okd, pid = tr["success"][fi].astype(bool), tr["subtask_id"][fi].astype(np.int64)
TP90 = {}
for p, n in enumerate(names):
    d = dur[okd & (pid == p)]
    if len(d) < 5:
        d = dur[okd & np.isin(pid, [q for q, m in enumerate(names) if SKILL.get(m) == SKILL.get(n)])]
    TP90[n] = float(np.percentile(d if len(d) >= 5 else dur[okd], 90))
TP_ALL = float(np.percentile(dur[okd], 90))
goto = lambda s: s["kind"] == "nav" or SKILL.get(s["subtask"]) in ("go to", "move", "explore") or s["subtask"].startswith("go to")


# ---------- fire rules: f(series, seg, lo, hi) -> first fire time in [lo, hi) or None; series = dict(t=..., <keys>)
def win(x, lo, hi):
    m = (x["t"] >= lo) & (x["t"] < hi)
    return {k: v[m] for k, v in x.items()}


def above(key, thr):
    def f(x, s, lo, hi):
        w = win(x, lo, hi); i = np.flatnonzero(w[key] > thr)
        return w["t"][i[0]] if len(i) else None
    return f


def below_for(key, thr, k):
    def f(x, s, lo, hi):
        w = win(x, lo, hi); t0 = None
        for t, v in zip(w["t"], w[key]):
            if v < thr:
                t0 = t if t0 is None else t0
                if t - t0 >= k: return t
            else:
                t0 = None
        return None
    return f


def above_for(key, thr, k):
    def f(x, s, lo, hi):
        y = dict(x); y["_n"] = -x[key]
        return below_for("_n", -thr, k)(y, s, lo, hi)
    return f


def ema(x, key, tau):
    if tau <= 0: return x[key]
    y = np.empty_like(x[key]); y[0] = x[key][0]
    for i in range(1, len(y)):
        a = 1 - np.exp(-(x["t"][i] - x["t"][i - 1]) / tau); y[i] = y[i - 1] + a * (x[key][i] - y[i - 1])
    return y


def vcap(key, gap=None, deficit=None, tau=0.0):
    def f(x, s, lo, hi):
        T = max(TP90.get(s["subtask"], TP_ALL), 1.0)
        w = win(x, s["start"], hi)
        if not len(w["t"]): return None
        p = ema(w, key, tau); cap = np.minimum(1, (w["t"] - s["start"]) / T)
        on = w["t"] >= lo
        if gap is not None:
            i = np.flatnonzero(on & (p < cap - gap))
        else:
            dt = np.diff(w["t"], prepend=w["t"][0]) * on
            i = np.flatnonzero(np.cumsum(np.maximum(0, cap - p) * dt) > deficit)
        return w["t"][i[0]] if len(i) else None
    return f


def surprise(sig):
    def f(x, s, lo, hi):
        w = win(x, s["start"], hi)
        if len(w["t"]) < 2: return None
        ma = np.array([w["prog"][(w["t"] > t - 1) & (w["t"] <= t)].mean() for t in w["t"]])
        prev = np.interp(w["t"] - 1, w["t"], w["progh"], left=np.nan)
        i = np.flatnonzero((w["t"] >= lo) & (w["t"] - 1 >= w["t"][0]) & (prev - ma > sig))
        return w["t"][i[0]] if len(i) else None
    return f


def gated(a, ka, g, b, kb, p):
    def f(xs, s, lo, hi):
        tg = above(ka, g)(xs[a], s, lo, hi)
        return None if tg is None else above(kb, p)(xs[b], s, tg, hi)
    return f


def either(fa, fb):
    def f(xs, s, lo, hi):
        c = [t for t in (fa(xs, s, lo, hi), fb(xs, s, lo, hi)) if t is not None]
        return min(c) if c else None
    return f


def switch(fg, fm):
    return lambda xs, s, lo, hi: (fg if goto(s) else fm)(xs, s, lo, hi)


on = lambda src, rule: (lambda xs, s, lo, hi: rule(xs[src], s, lo, hi))


# ---------- scoring
def windows(segs):
    comp, fail = [], []
    for s in segs:
        ok = s["verdict"] == "success" if s["kind"] == "chain" else s.get("skill_success") is True
        bad = s["verdict"] == "failure" if s["kind"] == "chain" else s.get("skill_success") is False
        if ok or bad: comp.append((s, ok, s["end"], s["start"], s["end"] + max(TOLS)))
        t0 = s["start"]
        for a, b, r in sorted(s["interventions"]):
            if r == "teleop" and a > t0: fail.append((s, True, a, t0, a + max(TOLS)))
            t0 = max(t0, b)
        if t0 < s["end"]: fail.append((s, False, s["end"], t0, s["end"]))
    return comp, fail


def score(ev, fire):
    res = []
    fires = [(e, tau, fire(s, lo, hi)) for s, e, tau, lo, hi in ev]
    for tol in TOLS:
        pos = [(t, f) for e, t, f in fires if e]
        c = sum(f is not None and abs(f - t) <= tol for t, f in pos)
        fa = sum(f is not None and f < t - tol for t, f in pos) + sum(f is not None for e, t, f in fires if not e)
        res += [f"{c}/{len(pos)}", f"{fa}/{len(fires)}"]
    d = np.array([f - t for e, t, f in fires if e and f is not None])
    res.append(f"{np.median(d):+.1f} / {np.mean(np.abs(d)):.1f} (n={len(d)})" if len(d) else "–")
    return res


def load(g, att_ids):
    xs = {}
    def per(z, tkey, keys):
        out = {}
        for i, a in enumerate(z["atts"]):
            for sid in np.unique(z["seg"][z["att"] == i]):
                m = (z["att"] == i) & (z["seg"] == sid); o = np.argsort(z[tkey][m])
                out[(str(a), int(sid))] = {"t": z[tkey][m][o].astype(np.float64), **{k: f(z, m)[o] for k, f in keys.items()}}
        return out
    for mod, suf in (("visual", ""), ("spatial", "_target")):
        for nm, c in VAL.items():
            p = f"{R}/results/{g}/{c}{suf}_9999.npz"
            if os.path.exists(p):
                z = np.load(p); ks = {"prog": lambda z, m: z["value"][m].astype(np.float64) + 1}
                if "value_h" in z.files: ks["progh"] = lambda z, m: z["value_h"][m].astype(np.float64) + 1
                xs[f"{nm} {mod}"] = per(z, "time", ks)
        p = f"{R}/results/{g}/{PD}{suf}_9999.npz"
        if os.path.exists(p):
            xs[f"pdone {mod}"] = per(np.load(p), "time", {"p0": lambda z, m: z["probs"][m][:, 0].astype(np.float64),
                                                         "pK": lambda z, m: z["probs"][m][:, -1].astype(np.float64)})
    for v in ("", "_target"):
        p = f"{R}/results/{g}/robometer{v}.npz"
        if os.path.exists(p):
            xs["Robometer" + (" +target" if v else "")] = per(np.load(p), "t_done", {"prog": lambda z, m: z["progress"][m],
                                                                                   "succ": lambda z, m: z["success"][m]})
    for j in ("guardian", "qwen"):
        p = f"{R}/results/{g}/judge_{j}.npz"
        if os.path.exists(p):
            xs[j.capitalize()] = per(np.load(p), "t_done", {"yes": lambda z, m: (z["answer"][m] == 1).astype(float),
                                                            "no": lambda z, m: (z["answer"][m] == 0).astype(float)})
    return xs


def load_system(g):
    """-> (segments with 'att', completion windows, failure windows, series X[method][(att, seg)])."""
    atts = [a["id"] for a in json.load(open(f"{R}/cache/{g}/attempts.json")) if a["cached"]]
    segs = []
    for a in atts:
        for s in json.load(open(f"{R}/cache/{g}/{a}/segments.json")):
            s["att"] = a; segs.append(s)
    comp, fail = windows(segs)
    return segs, comp, fail, load(g, atts)


KEYS = ("t", "prog", "progh", "p0", "pK", "succ", "yes", "no")


def xs_for(X, s):
    return {k: X[k].get((s["att"], s["id"]), {kk: np.zeros(0) for kk in KEYS}) for k in X}


def rules(X):
    """Completion and failure rules available for these series: [(method, rule, fire(xs, seg, lo, hi))] x 2."""
    have = lambda *k: all(x in X for x in k)
    C, F = [], []
    for mod in ("visual", "spatial"):
        for nm in VAL:
            k = f"{nm} {mod}"
            if not have(k): continue
            C.append((k, "progress > 0.9", on(k, above("prog", .9))))
            F.append((k, "V_cap p90 gap 0.1", on(k, vcap("prog", gap=.1))))
            F.append((k, "V_cap p90 deficit > 1", on(k, vcap("prog", deficit=1))))
            F.append((k, "V_cap p90 deficit > 1, EMA 1 s", on(k, vcap("prog", deficit=1, tau=1))))
            F.append((k, "floor: progress < 0.05 for 3 s", on(k, below_for("prog", .05, 3))))
            if nm != "term_st":
                F.append((k, "Bellman surprise > 0.1", on(k, surprise(.1))))
        pk = f"pdone {mod}"
        if have(pk):
            C.append((pk, "P(done within 1 s) > 0.2", on(pk, above("p0", .2))))
            F.append((pk, "P(not within 30 s) > 0.8 for 5 s", on(pk, above_for("pK", .8, 5))))
            vk = f"hist8 {mod}"
            if have(vk):
                C.append((f"{vk} + {pk}", "Gated: value > 0.4, then P > 0.2", gated(vk, "prog", .4, pk, "p0", .2)))
                C.append((f"{vk} + {pk}", "OR: value > 0.95 or P > 0.2", either(on(vk, above("prog", .95)), on(pk, above("p0", .2)))))
                C.append((f"{vk} + {pk}", "Switch: go-to value > 0.9, else P > 0.2", switch(on(vk, above("prog", .9)), on(pk, above("p0", .2)))))
    for rk in ("Robometer", "Robometer +target"):
        if not have(rk): continue
        C.append((rk, "progress > 0.9", on(rk, above("prog", .9))))
        C.append((rk, "success > 0.5", on(rk, above("succ", .5))))
        F.append((rk, "V_cap p90 gap 0.1", on(rk, vcap("prog", gap=.1))))
        F.append((rk, "V_cap p90 deficit > 1", on(rk, vcap("prog", deficit=1))))
        F.append((rk, "floor: progress < 0.05 for 3 s", on(rk, below_for("prog", .05, 3))))
        if have("pdone visual"):
            pk = "pdone visual"
            C.append((f"{rk} + P_visual", "Gated: progress > 0.4, then P > 0.2", gated(rk, "prog", .4, pk, "p0", .2)))
            C.append((f"{rk} + P_visual", "OR: progress > 0.95 or P > 0.2", either(on(rk, above("prog", .95)), on(pk, above("p0", .2)))))
            C.append((f"{rk} + P_visual", "Switch: go-to progress > 0.9, else P > 0.2", switch(on(rk, above("prog", .9)), on(pk, above("p0", .2)))))
    for j in ("Guardian", "Qwen"):
        if have(j):
            C.append((j, "first True", on(j, above("yes", .5))))
            F.append((j, "first False", on(j, above("no", .5))))
    return C, F


def main():
    for sysname, g in G.items():
        segs, comp, fail, X = load_system(g)
        C, F = rules(X)
        print(f"\n### {sysname}\n")
        print(f"{sum(e for _, e, *_ in comp)} successful + {sum(not e for _, e, *_ in comp)} failed subtasks; "
              f"{sum(e for _, e, *_ in fail)} takeovers in {len(fail)} policy stretches. Missing: "
              + (", ".join(k for k in [f"{n} {m}" for m in ("visual", "spatial") for n in VAL] + ["pdone visual", "pdone spatial", "Robometer", "Qwen"] if k not in X) or "none"))
        for title, ev, rs, cols in (("Completion", comp, C, "Premature/false"), ("Failure", fail, F, "False failure")):
            print(f"\n{title}\n\n| Method | Rule | Caught @3s | {cols} @3s | Caught @5s | {cols} @5s | Latency median / MAE |\n|---|---|---|---|---|---|---|")
            for m, r, fn in rs:
                print(f"| {m} | {r} | " + " | ".join(score(ev, lambda s, lo, hi: fn(xs_for(X, s), s, lo, hi))) + " |")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

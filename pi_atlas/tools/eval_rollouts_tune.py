"""Combined threshold search for the eval-comparison detector rules, then scoring on all the data.

Split: per system, 50% of the attempts (seed 0) form the tuning half; the halves of all systems are pooled. Every rule
family (eval_rollouts_heuristics.py primitives: same windows, events and scoring) is run over its threshold grid on the
pooled tuning windows of the systems that have its signals; the chosen setting maximises caught rate - false rate at
3 s tolerance (ties: smaller |median latency|, then the first grid point). The chosen rules are then scored per system
on ALL attempts (tuning half included) and on all systems pooled.

    python pi_atlas/tools/eval_rollouts_tune.py OUT_DIR [--workers N]
      -> OUT_DIR/tuned.json (split, chosen parameters, tuning scores), OUT_DIR/tuned_tables.md

tuned_rules(X, tuned) gives a system's rules with the chosen thresholds, as eval_rollouts_heuristics.rules(X) does
(used by viz/build.py).
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import eval_rollouts_heuristics as H  # noqa: E402

TOL = 3
SEED = 0
G_VAL = [.5, .6, .7, .8, .85, .9, .95]
G_P = [.05, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9]
G_GATE = [.2, .4, .6, .8]
G_GATE_RBM = [.1, .2, .3, .4, .6]
G_P2 = [.05, .1, .2, .3, .5, .7, .9]
G_OR_T = [.8, .9, .95]
G_OR_P = [.1, .2, .3, .5, .7, .9]
G_RBM = [.3, .4, .5, .6, .7, .8, .9]
G_SUCC = [.3, .5, .7, .9]
G_GAP = [0, .1, .2, .3, .4, .5, .6]
G_DEF = [.25, .5, 1, 2, 3, 5, 8]
G_EMA = [(t, x) for t in (.5, 1, 2) for x in (.5, 1, 2, 3, 5)]
G_FLOOR = [(q, k) for q in (.05, .1, .2) for k in (1, 2, 3, 5, 8)]
G_SURP = [.05, .1, .15, .2, .3, .4, .5]
G_NOT30 = [(q, k) for q in (.6, .7, .8, .9, .95) for k in (1, 2, 3, 5, 8)]


def families():
    """[(kind, method, family, needs, grid, make(p) -> fire(xs, seg, lo, hi), label(p))]."""
    on, F = H.on, []
    for mod in ("visual", "spatial"):
        pk = f"pdone {mod}"
        for nm in H.VAL:
            k = f"{nm} {mod}"
            F.append(("completion", k, "progress > t", [k], G_VAL, lambda t, k=k: on(k, H.above("prog", t)), lambda t: f"progress > {t}"))
            F.append(("failure", k, "V_cap gap", [k], G_GAP, lambda g, k=k: on(k, H.vcap("prog", gap=g)), lambda g: f"V_cap p90 gap {g}"))
            F.append(("failure", k, "V_cap deficit", [k], G_DEF, lambda x, k=k: on(k, H.vcap("prog", deficit=x)), lambda x: f"V_cap p90 deficit > {x}"))
            F.append(("failure", k, "V_cap deficit EMA", [k], G_EMA, lambda p, k=k: on(k, H.vcap("prog", deficit=p[1], tau=p[0])),
                      lambda p: f"V_cap p90 deficit > {p[1]}, EMA {p[0]} s"))
            F.append(("failure", k, "floor", [k], G_FLOOR, lambda p, k=k: on(k, H.below_for("prog", p[0], p[1])), lambda p: f"floor: progress < {p[0]} for {p[1]} s"))
            if nm != "term_st":
                F.append(("failure", k, "surprise", [k], G_SURP, lambda s, k=k: on(k, H.surprise(s)), lambda s: f"Bellman surprise > {s}"))
            m = f"{k} + {pk}"
            F.append(("completion", m, "Gated", [k, pk], [(g, p) for g in G_GATE for p in G_P2],
                      lambda q, k=k, pk=pk: H.gated(k, "prog", q[0], pk, "p0", q[1]), lambda q: f"Gated: value > {q[0]}, then P > {q[1]}"))
            F.append(("completion", m, "OR", [k, pk], [(t, p) for t in G_OR_T for p in G_OR_P],
                      lambda q, k=k, pk=pk: H.either(on(k, H.above("prog", q[0])), on(pk, H.above("p0", q[1]))), lambda q: f"OR: value > {q[0]} or P > {q[1]}"))
            F.append(("completion", m, "Switch", [k, pk], [(t, p) for t in G_OR_T for p in G_OR_P],
                      lambda q, k=k, pk=pk: H.switch(on(k, H.above("prog", q[0])), on(pk, H.above("p0", q[1]))), lambda q: f"Switch: go-to value > {q[0]}, else P > {q[1]}"))
        F.append(("completion", pk, "P(done now) > p", [pk], G_P, lambda p, pk=pk: on(pk, H.above("p0", p)), lambda p: f"P(done now) > {p}"))
        F.append(("failure", pk, "P(not within 30 s)", [pk], G_NOT30, lambda q, pk=pk: on(pk, H.above_for("pK", q[0], q[1])), lambda q: f"P(not within 30 s) > {q[0]} for {q[1]} s"))
    for rk in ("Robometer", "Robometer +target"):
        pk = "pdone visual"
        F.append(("completion", rk, "progress > t", [rk], G_RBM, lambda t, rk=rk: on(rk, H.above("prog", t)), lambda t: f"progress > {t}"))
        F.append(("completion", rk, "success > s", [rk], G_SUCC, lambda t, rk=rk: on(rk, H.above("succ", t)), lambda t: f"success > {t}"))
        F.append(("failure", rk, "V_cap gap", [rk], G_GAP, lambda g, rk=rk: on(rk, H.vcap("prog", gap=g)), lambda g: f"V_cap p90 gap {g}"))
        F.append(("failure", rk, "V_cap deficit", [rk], G_DEF, lambda x, rk=rk: on(rk, H.vcap("prog", deficit=x)), lambda x: f"V_cap p90 deficit > {x}"))
        F.append(("failure", rk, "floor", [rk], G_FLOOR, lambda p, rk=rk: on(rk, H.below_for("prog", p[0], p[1])), lambda p: f"floor: progress < {p[0]} for {p[1]} s"))
        m = f"{rk} + P_visual"
        F.append(("completion", m, "Gated", [rk, pk], [(g, p) for g in G_GATE_RBM for p in G_P2],
                  lambda q, rk=rk, pk=pk: H.gated(rk, "prog", q[0], pk, "p0", q[1]), lambda q: f"Gated: progress > {q[0]}, then P > {q[1]}"))
        F.append(("completion", m, "OR", [rk, pk], [(t, p) for t in (.5, .7, .9) for p in G_OR_P],
                  lambda q, rk=rk, pk=pk: H.either(on(rk, H.above("prog", q[0])), on(pk, H.above("p0", q[1]))), lambda q: f"OR: progress > {q[0]} or P > {q[1]}"))
        F.append(("completion", m, "Switch", [rk, pk], [(t, p) for t in (.5, .7, .9) for p in G_OR_P],
                  lambda q, rk=rk, pk=pk: H.switch(on(rk, H.above("prog", q[0])), on(pk, H.above("p0", q[1]))), lambda q: f"Switch: go-to progress > {q[0]}, else P > {q[1]}"))
    for j in ("Guardian", "Qwen"):
        F.append(("completion", j, "first True", [j], [None], lambda _, j=j: on(j, H.above("yes", .5)), lambda _: "first True"))
        F.append(("failure", j, "first False", [j], [None], lambda _, j=j: on(j, H.above("no", .5)), lambda _: "first False"))
    return F


def fkey(f):
    return f"{f[0]}|{f[1]}|{f[2]}"


def tuned_rules(X, tuned):
    """(completion, failure) rules of a system with the chosen thresholds: [(method, label, fire)] each, plus keys."""
    C, Fl = [], []
    for f in families():
        kind, m, fam, needs, grid, make, label = f
        t = tuned.get(fkey(f))
        if t is None or not all(n in X for n in needs):
            continue
        p = t["param"] if not isinstance(t["param"], list) else tuple(t["param"])
        (C if kind == "completion" else Fl).append((m, label(p), make(p), fkey(f)))
    return C, Fl


# ---------- search (module globals for the forked workers)
DATA, FAMS, TUNE = {}, [], {}


def counts(fire, ev):
    c = fa = npos = 0; d = []
    for s, e, tau, lo, hi, xs in ev:
        f = fire(xs, s, lo, hi)
        if e:
            npos += 1
            if f is not None:
                d.append(f - tau)
                if abs(f - tau) <= TOL: c += 1
                elif f < tau - TOL: fa += 1
        elif f is not None:
            fa += 1
    return c, fa, npos, len(ev), (float(np.median(d)) if d else None)


def search(i):
    kind, m, fam, needs, grid, make, label = FAMS[i]
    ev = [w for name, (segs, comp, fail, X, evs) in DATA.items() if all(n in X for n in needs)
          for w in evs[kind] if w[0]["att"] in TUNE[name]]
    if not ev:
        return i, None
    best = None
    for p in grid:
        c, fa, npos, nwin, med = counts(make(p), ev)
        obj = (c / npos if npos else 0) - fa / nwin
        rank = (obj, -(abs(med) if med is not None else 1e9))
        if best is None or rank > best[0]:
            best = (rank, p, {"caught": c, "false": fa, "events": npos, "windows": nwin, "median_latency": med, "objective": round(obj, 4)})
    return i, {"param": best[1], "label": label(best[1]), "tune": best[2], "grid": len(grid)}


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
    rng = np.random.default_rng(SEED)
    for name, g in H.G.items():
        segs, comp, fail, X = H.load_system(g)
        evs = {k: [(s, e, tau, lo, hi, H.xs_for(X, s)) for s, e, tau, lo, hi in v] for k, v in (("completion", comp), ("failure", fail))}
        DATA[name] = (segs, comp, fail, X, evs)
        atts = sorted({s["att"] for s in segs})
        TUNE[name] = set(atts) if "--all" in sys.argv else set(rng.permutation(atts)[: len(atts) // 2].tolist())  # --all: oracle upper bound
        print(f"{name}: {len(atts)} attempts, tuning half {len(TUNE[name])}", flush=True)
    FAMS.extend(families())
    with Pool(workers) as pool:
        res = dict(pool.map(search, range(len(FAMS))))
    tuned = {fkey(FAMS[i]): r for i, r in res.items() if r is not None}
    json.dump({"objective": f"caught rate - false rate at {TOL} s, pooled tuning half", "seed": SEED,
               "tuning_attempts": {k: sorted(v) for k, v in TUNE.items()}, "rules": tuned}, open(out / "tuned.json", "w"), indent=1)
    # score on ALL attempts, per system and pooled
    lines = []
    hdr = lambda fa: f"| Method | Rule (tuned) | Caught @3s | {fa} @3s | Caught @5s | {fa} @5s | Latency median / MAE |\n|---|---|---|---|---|---|---|"
    pooled = {}
    for name, (segs, comp, fail, X, evs) in DATA.items():
        C, Fl = tuned_rules(X, tuned)
        lines.append(f"\n### {name}\n")
        for title, ev, rs, fa in (("Completion", comp, C, "Premature/false"), ("Failure", fail, Fl, "False failure")):
            lines.append(f"\n{title}\n\n{hdr(fa)}")
            for m, lab, fn, key in rs:
                lines.append(f"| {m} | {lab} | " + " | ".join(H.score(ev, lambda s, lo, hi: fn(H.xs_for(X, s), s, lo, hi))) + " |")
                pooled.setdefault((title, m, lab, fa), []).extend((s, e, tau, lo, hi, X, fn) for s, e, tau, lo, hi in ev)
    lines.append("\n### All systems pooled\n")
    for title in ("Completion", "Failure"):
        rows = [(k, v) for k, v in pooled.items() if k[0] == title]
        lines.append(f"\n{title}\n\n{hdr(rows[0][0][3])}")
        for (t, m, lab, fa), v in rows:
            ev = [(s, e, tau, lo, hi) for s, e, tau, lo, hi, X, fn in v]
            fmap = {id(s): (X, fn) for s, e, tau, lo, hi, X, fn in v}
            lines.append(f"| {m} | {lab} | " + " | ".join(H.score(ev, lambda s, lo, hi: fmap[id(s)][1](H.xs_for(fmap[id(s)][0], s), s, lo, hi))) + " |")
    (out / "tuned_tables.md").write_text("\n".join(lines) + "\n")
    print(f"{len(tuned)} rule families tuned -> {out}", flush=True)


if __name__ == "__main__":
    main()

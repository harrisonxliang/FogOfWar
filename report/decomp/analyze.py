"""Blunder rates per arm with paired bootstrap CIs against the fog baseline, using Harrison's Stockfish
judge (sfjudge_v11.jsonl, values aligned with evalpos legal lists). Same definitions as his analyze_oracle.py:
regret = min(max(J) - J[chosen], 3000); piece blunder = regret >= 300.
Usage: python -P -E analyze.py [rows.jsonl]"""
import json, os, sys, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "rows.jsonl")
E = {(r["game"], r["ply"]): r for r in map(json.loads, open(os.path.join(HERE, "data", "evalpos_v11_sub.jsonl")))}
SJ = {(r["game"], r["ply"]): r["SJ"] for r in map(json.loads, open(os.path.join(HERE, "data", "sfjudge_v11.jsonl")))}
R = {(r["game"], r["ply"]): r for r in map(json.loads, open(rows_path))}
ARMS = ["fog", "cover", "oracle25", "oracle25_lam0", "oracle25_nomix", "oracle25_norisk", "oracle25_plain"]
ARMS = [a for a in ARMS if any(a in r for r in R.values())]


def sreg(k, u):
    J = [x for x in SJ[k] if x is not None]
    if u is None or u not in E[k]["legal"]:
        return None
    v = SJ[k][E[k]["legal"].index(u)]
    return None if v is None or not J else min(max(J) - v, 3000)


K = [k for k in R if k in SJ and all(sreg(k, R[k].get(a)) is not None for a in ARMS)]
errors = collections.Counter(a for k in R for a in ARMS if f"e_{a}" in R[k])
rng = np.random.default_rng(0)


def ci(x):
    x = np.asarray(x, float)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(3000)]
    return f"{x.mean():+5.1f} [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]"


print(f"positions judged: {len(K)} of {len(R)} rows;  planner errors per arm: {dict(errors) or 'none'}")
print(f"true board in the scored set (fog): {np.mean([R[k]['truth_present'] for k in K]):.1%};  "
      f"median true-board weight {np.median([R[k]['truth_w'] for k in K]):.3f};  "
      f"median budget {np.median([R[k]['spent'] for k in K]):.1f} s")
for a in ARMS:
    rc = collections.Counter(R[k].get("r_" + a, 0) for k in K)
    print(f"  rounds completed, {a:16s}: " + "  ".join(f"{r}:{c}" for r, c in sorted(rc.items())))
print()
for lo, hi, lab in ((16, 40, "moves 8-20"), (40, 70, "moves 20-35"), (70, 101, "moves 35-50"), (0, 999, "all")):
    ks = [k for k in K if lo <= k[1] < hi]
    if not ks:
        continue
    base = np.array([sreg(k, R[k]["fog"]) >= 300 for k in ks], float)
    print(f"{lab}  n={len(ks)}")
    print(f"  {'arm':18s} {'blunder':>8s} {'regret':>7s}   change vs fog (points, paired 95% CI)")
    for a in ARMS:
        x = np.array([sreg(k, R[k][a]) for k in ks], float)
        print(f"  {a:18s} {np.mean(x >= 300):7.1%} {x.mean():7.0f}   {ci(100 * ((x >= 300) - base))}")
    print()
# how often each oracle variant picks a different move than oracle25
o = "oracle25"
if o in ARMS:
    for a in ARMS:
        if a.startswith("oracle25_"):
            dev = np.mean([R[k][a] != R[k][o] for k in K])
            print(f"{a:18s} differs from {o} in {dev:.1%} of positions")

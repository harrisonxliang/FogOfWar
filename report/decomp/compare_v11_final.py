import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data")
E = {(r["game"], r["ply"]): r for r in map(json.loads, open(os.path.join(D, "evalpos_v11_sub.jsonl")))}
SJ = {(r["game"], r["ply"]): r["SJ"] for r in map(json.loads, open(os.path.join(D, "sfjudge_v11.jsonl")))}
V = {(r["game"], r["ply"]): r for r in map(json.loads, open(os.path.join(D, "sweep_v11code.jsonl")))}
O = {(r["game"], r["ply"]): r for r in map(json.loads, open(os.path.join(D, "sweep_oracle.jsonl")))}
R = {(r["game"], r["ply"]): r for r in map(json.loads, open(os.path.join(HERE, "rows.jsonl")))}
def sreg(k, u):
    J = [x for x in SJ[k] if x is not None]
    if u is None or u not in E[k]["legal"]: return None
    v = SJ[k][E[k]["legal"].index(u)]
    return None if v is None or not J else min(max(J) - v, 3000)
arms = {"arena move (v11 live)": lambda k: E[k]["played"],
        "v11 planner, fog": lambda k: V[k]["x1"],
        "v11 planner, cover": lambda k: O[k]["cover"],
        "v11 planner, oracle25": lambda k: O[k]["oracle25"],
        "final planner, fog": lambda k: R[k]["fog"],
        "final planner, cover": lambda k: R[k]["cover"],
        "final planner, oracle25": lambda k: R[k]["oracle25"],
        "final planner, oracle25 plain": lambda k: R[k]["oracle25_plain"]}
K = [k for k in R if k in V and k in O and k in SJ and all(sreg(k, f(k)) is not None for f in arms.values())]
rng = np.random.default_rng(0)
def ci(x):
    x = np.asarray(x, float); bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(3000)]
    return f"{x.mean():+5.1f} [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]"
print(f"n={len(K)} common judged positions")
print(f"v11 sweep: truth absent {1-np.mean([O[k]['truth_present'] for k in K]):.1%}, median truth weight {np.median([O[k]['truth_w'] for k in K]):.3f}")
print(f"final:     truth absent {1-np.mean([R[k]['truth_present'] for k in K]):.1%}, median truth weight {np.median([R[k]['truth_w'] for k in K]):.3f}")
for lo, hi, lab in ((16, 40, "moves 8-20"), (40, 70, "moves 20-35"), (70, 101, "moves 35-50"), (0, 999, "all")):
    ks = [k for k in K if lo <= k[1] < hi]
    base = np.array([sreg(k, V[k]["x1"]) >= 300 for k in ks], float)
    print(f"\n{lab}  n={len(ks)}")
    print(f"  {'arm':32s} {'blunder':>8s} {'regret':>7s}   vs v11 planner fog (points, paired 95% CI)")
    for name, f in arms.items():
        x = np.array([sreg(k, f(k)) for k in ks], float)
        print(f"  {name:32s} {np.mean(x >= 300):7.1%} {x.mean():7.0f}   {ci(100 * ((x >= 300) - base))}")
# oracle gap in each planner
for tag, fog, orc in (("v11", lambda k: V[k]["x1"], lambda k: O[k]["oracle25"]), ("final", lambda k: R[k]["fog"], lambda k: R[k]["oracle25"])):
    g = np.array([(sreg(k, fog(k)) >= 300) - (sreg(k, orc(k)) >= 300) for k in K], float)
    print(f"\noracle gap (fog minus oracle25 blunder points), {tag} planner: {ci(100*g)}")

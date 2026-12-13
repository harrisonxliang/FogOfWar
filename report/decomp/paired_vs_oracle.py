import json, os, sys, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
E = {(r["game"], r["ply"]): r for r in map(json.loads, open(os.path.join(HERE, "data", "evalpos_v11_sub.jsonl")))}
SJ = {(r["game"], r["ply"]): r["SJ"] for r in map(json.loads, open(os.path.join(HERE, "data", "sfjudge_v11.jsonl")))}
R = {(r["game"], r["ply"]): r for r in map(json.loads, open(os.path.join(HERE, "rows.jsonl")))}
ARMS = ["fog", "cover", "oracle25", "oracle25_lam0", "oracle25_nomix", "oracle25_norisk", "oracle25_plain"]
def sreg(k, u):
    J = [x for x in SJ[k] if x is not None]
    if u is None or u not in E[k]["legal"]: return None
    v = SJ[k][E[k]["legal"].index(u)]
    return None if v is None or not J else min(max(J) - v, 3000)
K = [k for k in R if k in SJ and all(sreg(k, R[k].get(a)) is not None for a in ARMS)]
rng = np.random.default_rng(0)
def ci(x):
    x = np.asarray(x, float)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(3000)]
    return f"{x.mean():+5.1f} [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]"
base = np.array([sreg(k, R[k]["oracle25"]) >= 300 for k in K], float)
basereg = np.array([sreg(k, R[k]["oracle25"]) for k in K], float)
print(f"n={len(K)}  paired change vs oracle25 (blunder points; regret cp)")
for a in ["oracle25_lam0", "oracle25_nomix", "oracle25_norisk", "oracle25_plain"]:
    x = np.array([sreg(k, R[k][a]) for k in K], float)
    print(f"  {a:18s} blunder {ci(100 * ((x >= 300) - base))}   regret {ci(x - basereg)}")
# cover vs fog restricted to the positions where the truth was missing from the scored set
miss = [k for k in K if not R[k]["truth_present"]]
f = np.array([sreg(k, R[k]["fog"]) >= 300 for k in miss], float)
c = np.array([sreg(k, R[k]["cover"]) >= 300 for k in miss], float)
o = np.array([sreg(k, R[k]["oracle25"]) >= 300 for k in miss], float)
print(f"\ntruth missing from the scored set: n={len(miss)}  fog blunder {f.mean():.1%}  cover {c.mean():.1%}  oracle25 {o.mean():.1%}")
print(f"  cover vs fog {ci(100*(c-f))}   oracle25 vs fog {ci(100*(o-f))}")
pres = [k for k in K if R[k]["truth_present"]]
f = np.array([sreg(k, R[k]["fog"]) >= 300 for k in pres], float)
o = np.array([sreg(k, R[k]["oracle25"]) >= 300 for k in pres], float)
print(f"truth present (fog == cover): n={len(pres)}  fog {f.mean():.1%}  oracle25 {o.mean():.1%}  {ci(100*(o-f))}")
# truth weight quartiles under fog -> blunder rate
tw = np.array([R[k]["truth_w"] for k in pres]); fb = f
qs = np.quantile(tw, [0, .25, .5, .75, 1])
print("\nfog blunder rate by true-board weight quartile (truth present):")
for lo, hi in zip(qs[:-1], qs[1:]):
    m = (tw >= lo) & (tw <= hi)
    print(f"  weight {lo:.3f}-{hi:.3f}  n={m.sum():4d}  blunder {fb[m].mean():.1%}")
# how often the shipped planner already plays the oracle move
same = np.mean([R[k]["fog"] == R[k]["oracle25"] for k in K])
print(f"\nfog picks the same move as oracle25 in {same:.1%} of positions")

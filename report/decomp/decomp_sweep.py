"""Decomposition of the oracle gap on the FINAL planner (v18/v19 code in the working tree).

Replays Harrison's 1,077 judged v11 positions (reports/v11_diag/evalpos_v11_sub.jsonl) through the
live pipeline (bot/entry.py: capmark weighter -> tracker prior -> score_worlds(max_scored=4096) ->
plausibility + opening prior -> capture-risk penalties -> plan_move) and plays each position under
several arms with the SAME seed and budget (arena wall time spent on that move, as in his sweep):

  fog              the planner as shipped
  cover            true board guaranteed in the scored set (median weight), nothing else changed
  oracle25         true board present with >= 25% of the weight
  oracle25_lam0    ... and the worst-board term off (lam = 0)
  oracle25_nomix   ... and both uniform mixes off (epsilon = 0, epsilon_veto = 0)
  oracle25_norisk  ... and the king-loss penalty/exclusion off (risk_penalty = 0, risk_cap > 1)
  oracle25_plain   ... and all three off: a plain belief-weighted mean of the planner's own values

Inputs: copy evalpos_v11_sub.jsonl and sfjudge_v11.jsonl from origin/fow-value:reports/v11_diag/ into data/
(see RESULTS.md). Usage (from the repo root, .venv python):
  .venv/Scripts/python report/decomp/decomp_sweep.py --workers 6 [--games N] [--out report/decomp/rows.jsonl]
Differences from the arena: no repetition/reversal discouragers (need game history), laptop is faster
than the arena box (same budget for every arm, so the comparison is paired).
"""
import argparse, collections, dataclasses, json, os, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import chess
from tracker.cpp_tracker import CppTracker
from bot.configs import for_method
from bot.planner import plan_move
from bot.beliefs import make_weighter
from bot.entry import add_plausibility, set_endgame_terms, PRIOR_MIN_S
from bot.opening_prior import add_opening_prior
from bot.capture_risk import capture_risk_penalties
from referee import FowBoard

CAP = os.path.join(ROOT, "belief", "B_capmark_int8.onnx")
SF = (os.path.join(ROOT, "third_party", "stockfish", "win", "stockfish.exe") if os.name == "nt"
      else os.path.join(ROOT, "third_party", "stockfish", "linux", "stockfish"))
TEAM = "baby there's no plane"
SCORE_CAP = 4096
E = {(r["game"], r["ply"]): r for r in map(json.loads, open(os.path.join(HERE, "data", "evalpos_v11_sub.jsonl")))}


def arm_configs(cfg):
    R = dataclasses.replace
    return {
        "fog": cfg,
        "cover": cfg,
        "oracle25": cfg,
        "oracle25_lam0": R(cfg, lam=0.0),
        "oracle25_nomix": R(cfg, epsilon=0.0, epsilon_veto=0.0),
        "oracle25_norisk": R(cfg, risk_penalty=0.0, risk_cap=1.01),
        "oracle25_plain": R(cfg, lam=0.0, epsilon=0.0, epsilon_veto=0.0, risk_penalty=0.0, risk_cap=1.01),
    }


def run_game(args):
    gid, plies = args
    rows = []
    cfg = for_method("A", eval_mode="stockfish", sf_path=SF)
    set_endgame_terms(cfg.endgame_terms > 0)
    arms = arm_configs(cfg)
    d = json.load(open(os.path.join(ROOT, "local_games", "arena", f"{gid}.json"), encoding="utf-8"))
    me = d["white"] == TEAM
    fr = d["frames"]
    key = "white" if me else "black"
    ci = 0 if me else 1
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(CAP, me)
    ours = 0
    fb = FowBoard()
    last_obs = None
    for p in range(max(plies)):
        if p > 0:
            fb.push(chess.Move.from_uci(fr[p]["move"]))
        obs = fr[p][key]
        last_obs = obs
        W.observe(obs)
        if cfg.tracker_prior > 0 and tr.size() >= PRIOR_MIN_S and hasattr(tr, "set_prior"):
            try:
                tr.set_prior(W.log_marginals(), keep_top=float(cfg.tracker_keep_top))
            except Exception:
                pass
        tr.update(obs)
        if (p + 1) % 2 != (1 if me else 0):
            continue
        played = fr[p + 1]["move"]
        legal = tr.legal_moves()
        if p + 1 in plies and legal:
            seed = zlib.crc32(f"{gid}{p}".encode())
            spent = fr[p]["clocks"][ci] - fr[p + 1]["clocks"][ci] + 2.0
            spent = max(0.5, min(spent, 7.5))
            worlds = tr.worlds()
            lw = None
            if len(worlds) > 1:
                worlds, lw, _ = W.score_worlds(worlds, np.random.default_rng(seed), max_scored=SCORE_CAP)
                worlds = list(worlds)
            plies_played = 2 * ours + (0 if me else 1)
            if lw is not None and cfg.belief_temp != 1.0:
                lw = np.asarray(lw, float) / cfg.belief_temp
            if lw is not None and cfg.plaus_temp > 0:
                lw = add_plausibility(lw, worlds, me, cfg)
            if cfg.opening_prior > 0 and len(worlds) > 1:
                base = lw if lw is not None else np.zeros(len(worlds))
                lw = add_opening_prior(base, worlds, plies_played, cfg.opening_alpha)
            base_lw = np.zeros(len(worlds)) if lw is None else np.asarray(lw, float)
            truth = fb.board_fen()
            ti = next((i for i, w in enumerate(worlds) if w.board_fen() == truth), None)
            out = {"game": gid, "ply": p + 1, "spent": spent, "S": tr.size(), "scored": len(worlds),
                   "truth_present": ti is not None}
            # worlds with the truth guaranteed present
            W2 = list(worlds)
            L2 = base_lw.copy()
            if ti is None:
                tb = type(worlds[0])(fb.fen())
                tb.turn = me
                W2.append(tb)
                L2 = np.append(L2, np.median(base_lw))
                ti = len(W2) - 1
            pw = np.exp(L2 - L2.max()); pw /= pw.sum()
            out["truth_w"] = float(pw[ti])
            tw = max(0.25, pw[ti])
            q = np.delete(pw, ti)
            q = (1 - tw) * q / q.sum() if q.sum() > 0 else q
            pw2 = np.insert(q, ti, tw)
            orc_lw = np.log(np.maximum(pw2, 1e-300))
            danger = 0 if tr.danger() else None
            for name, acfg in arms.items():
                if name == "fog":
                    wl, ll = worlds, (None if lw is None else base_lw)
                elif name == "cover":
                    wl, ll = W2, L2
                else:
                    wl, ll = W2, orc_lw
                extra = {}
                if acfg.capture_risk > 0:
                    try:
                        extra = dict(capture_risk_penalties(last_obs, me, legal, wl, acfg.capture_risk))
                    except Exception:
                        extra = {}
                t0 = time.monotonic()
                try:
                    ch, dg = plan_move(wl, legal, me, acfg, spent, np.random.default_rng(seed),
                                       danger_index=danger, log_weights=ll, extra_penalties=extra, ply=p)
                except Exception as error:
                    ch, dg = None, {"error": repr(error)[:200]}
                out[name] = ch
                out["r_" + name] = dg.get("completed_rounds", 0)
                out["t_" + name] = round(time.monotonic() - t0, 2)
                if "error" in dg:
                    out["e_" + name] = dg["error"]
            rows.append(out)
        tr.record_move(chess.Move.from_uci(played))
        W.record_move(played)
        ours += 1
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--games", type=int, default=0, help="pilot: only the first N games")
    ap.add_argument("--out", default=os.path.join(HERE, "rows.jsonl"))
    a = ap.parse_args()
    from multiprocessing import Pool
    by = collections.defaultdict(set)
    for g, p in E:
        by[g].add(p)
    jobs = sorted(by.items())
    if a.games:
        jobs = jobs[: a.games]
    done = set()
    if os.path.exists(a.out):  # resume: games already written (rows are flushed per completed game) are skipped
        done = {json.loads(l)["game"] for l in open(a.out) if l.strip()}
        jobs = [j for j in jobs if j[0] not in done]
        print(f"resuming: {len(done)} games already done, {len(jobs)} to go", file=sys.stderr, flush=True)
    t0 = time.time()
    n = 0
    with Pool(a.workers) as pool, open(a.out, "a") as fh:
        for rows in pool.imap_unordered(run_game, jobs):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            n += len(rows)
            print(f"{n} positions  {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    print(f"done: {n} positions in {time.time() - t0:.0f} s -> {a.out}", file=sys.stderr)

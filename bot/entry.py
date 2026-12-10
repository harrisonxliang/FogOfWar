#!/usr/bin/env python3
"""Protocol entry point: turns the planner library into an arena bot.

Speaks the referee's stdin/stdout protocol (see uniform_random.py, the
reference implementation this loop mirrors):
    in:  'fow' | '<w|b> <base> <increment>' | 64-char observations
         (one before EACH player's move) | a bare float = our clock = our turn
    out: 'ready' | 'move <uci>'
Diagnostics go to stderr only — stdout is protocol-sacred.

Usage (and the referee invocation for local games):
    .venv/Scripts/python bot/entry.py --method A
    .venv/Scripts/python referee.py --trusted-local \
        --white ".venv/Scripts/python bot/entry.py" \
        --black ".venv/Scripts/python uniform_random.py" --output game.json
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess
import numpy as np

from bot.beliefs import make_weighter
from bot.configs import for_method
from bot.planner import plan_move
from bot.stub_tracker import StubTracker

OBSERVATION_CHARACTERS = frozenset('?-PNBRQKpnbrqk')


# Time manager v3 (Dec 3): no single move above this. Arena profile of our
# last 8 games: moves 7-13 burned 10-12 s each while |S| was tiny and the
# planner saturated; moves 25+ then got 3-5 s, exactly where pieces were
# lost to hidden attackers the 8-world sample missed (rlkq4lbn ply 49).
# Opponents spend ~4.3 s/move flat. Never binds at 60+1.
# 7.5 (v11): at 6.0 the v10 arena games ended with 70-140 s unused (4.9 s/move
# average); remaining/16 still takes over below ~110 s so long games don't starve.
MOVE_CAP = 7.5
# Belief prior for the tracker's cap (CppTracker.set_prior) is computed only
# when S is already this large: ~20 ms per forward pass, and small sets can't
# reach the 100k cap in one expansion often enough to matter.
PRIOR_MIN_S = 5000


def add_plausibility(log_weights, worlds, side, cfg):
    """Plausibility prior (configs.plaus_temp): a strong opponent's hidden
    pieces sit where they are useful, so weight each scored world by the kernel
    eval from THEIR view. ~20 us per world. Fail-open."""
    try:
        from bot.cpp_search import cpp_eval
        plaus = np.array([cpp_eval(w, not side, fog=bool(cfg.plaus_fog))
                          for w in worlds], dtype=float)
        return np.asarray(log_weights, dtype=float) + plaus / cfg.plaus_temp
    except Exception:
        return log_weights


def set_kernel_toggles(cfg) -> None:
    """King/queen exposure scale and qsearch delta pruning (Python + kernel)."""
    try:
        import boardeval.evaluator as evaluator
        evaluator.KQ_EXPOSURE_SCALE = float(cfg.kq_exposure)
        evaluator.INVISIBLE_ATTACK_SCALE = float(cfg.invisible_attack)
        evaluator.QUEEN_EXPOSURE_SCALE = float(getattr(cfg, 'queen_exposure', 1.0))
        evaluator.SEEN_KEY_SCALE = float(getattr(cfg, 'seen_key', 1.0))
        evaluator.VISION_SCALE = float(getattr(cfg, 'vision_term', 0.0))
        evaluator.PAWN_FOG_SCALE = float(getattr(cfg, 'pawn_fog', 0.0))
        from bot.cpp_search import _get
        lib = _get()
        if lib is not None:
            for name, value in (('ft_set_queen_exposure', evaluator.QUEEN_EXPOSURE_SCALE),
                                ('ft_set_seen_key', evaluator.SEEN_KEY_SCALE),
                                ('ft_set_vision', evaluator.VISION_SCALE),
                                ('ft_set_pawn_fog', evaluator.PAWN_FOG_SCALE)):
                if hasattr(lib, name):
                    getattr(lib, name).argtypes = [__import__('ctypes').c_double]
                    getattr(lib, name)(float(value))
            if hasattr(lib, 'ft_set_kq_exposure'):
                lib.ft_set_kq_exposure(float(cfg.kq_exposure))
            if hasattr(lib, 'ft_set_invisible_attack'):
                lib.ft_set_invisible_attack(float(cfg.invisible_attack))
            if hasattr(lib, 'ft_set_delta'):
                lib.ft_set_delta(1 if cfg.delta_prune > 0 else 0)
    except Exception:
        pass


def set_piece_exposure(scale: float) -> None:
    """Mirror configs.piece_exposure into the Python evaluator and the kernel."""
    try:
        import boardeval.evaluator as evaluator
        evaluator.PIECE_EXPOSURE_SCALE = float(scale)
        from bot.cpp_search import _get
        lib = _get()
        if lib is not None and hasattr(lib, 'ft_set_piece_exposure'):
            lib.ft_set_piece_exposure(float(scale))
    except Exception:
        pass


def set_endgame_terms(on: bool) -> None:
    """Mirror configs.endgame_terms into the Python evaluator and the kernel."""
    try:
        import boardeval.evaluator as evaluator
        evaluator.ENDGAME_ON = bool(on)
        from bot.cpp_search import _get
        lib = _get()
        if lib is not None and hasattr(lib, 'ft_set_endgame'):
            lib.ft_set_endgame(1 if on else 0)
    except Exception:
        pass


def budget_for(remaining: float, increment: float) -> float:
    """Time manager v2: the arena bot was BANKING time (median 109 s left at
    game end) while finishing zero planner rounds — spend it. Spread the base
    over ~16 moves, bank most of the increment, never commit more than a
    quarter of what's left."""
    return max(0.1, min(remaining / 16.0 + 0.8 * increment, remaining / 4.0,
                        MOVE_CAP))


def tracker_budget(remaining: float) -> float:
    """Per-observation expansion budget for the exact tracker. In the arena
    BOTH pending observations are delivered after our clock starts
    (referee.Bot._move), so tracker time is charged to us."""
    return max(0.2, min(1.5, remaining / 60.0))


def make_tracker(kind, side, cap, seed, time_budget, park=0):
    """'exact' prefers the compiled core and falls back to pure Python if the
    library isn't built (e.g. the arena build step failed)."""
    if kind in ('exact', 'cpp'):
        from tracker.cpp_tracker import CppTracker, load
        if load() is not None:
            print('[bot] tracker: compiled', file=sys.stderr, flush=True)
            return CppTracker(side, cap=cap or 100_000, seed=seed, time_budget=time_budget,
                              park=int(park or 0))
        if kind == 'cpp':
            raise RuntimeError('compiled tracker requested but not built')
    if kind in ('exact', 'py'):
        from tracker.tracker import ExactTracker
        print('[bot] tracker: python', file=sys.stderr, flush=True)
        return ExactTracker(side, cap=cap or 5_000, seed=seed, time_budget=time_budget)
    return StubTracker(side)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', default='A', help='A|N|C (B/D pending own_worlds)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--tracker', default='exact', choices=('exact', 'cpp', 'py', 'stub'),
                        help='exact = compiled tracker if built, else Python (P2); '
                             'cpp / py force one; stub = one last-seen world')
    parser.add_argument('--cap', type=int, default=None,
                        help='exact tracker: max |S| (default 100k compiled, 5k Python; '
                             'see tracker/PROGRESS.md)')
    parser.add_argument('--belief', default='checkpoints/v1/belief.onnx',
                        help='ONNX belief model for likelihood weighting; '
                             'missing file = weighting off (uniform)')
    parser.add_argument('--no-belief', action='store_true',
                        help='force weighting off (the uniform ablation)')
    parser.add_argument('--score-cap', type=int, default=None,
                        help='max worlds scored by the belief model per turn (default cfg.score_cap)')
    parser.add_argument('--stockfish', default='auto',
                        help="Stockfish binary path, 'auto' (ZIP root stockfish/, "
                             "third_party/, PATH) or 'off' (handcrafted kernel only)")
    parser.add_argument('--cfg', action='append', default=[],
                        help='PlannerConfig override key=val (float), repeatable '
                             '— for the parameter sweep (bot/sweep.py)')
    args = parser.parse_args()

    if sys.stdin.readline().strip().lower() != 'fow':
        return
    header = sys.stdin.readline().split()
    if len(header) != 3 or header[0].lower() not in ('w', 'b'):
        raise ValueError('Expected color, base time, and increment')
    side = header[0].lower() == 'w'
    increment = float(header[2])

    overrides = {}
    for item in args.cfg:
        key, _, val = item.partition('=')
        try:
            overrides[key.strip()] = float(val)   # numeric dials (bot/sweep.py)
        except ValueError:
            overrides[key.strip()] = val.strip()  # Dec 8: string knobs (capture_risk_mode, tm_profile)
    # Method C's opponent model uses the same belief ONNX we weight with.
    overrides.setdefault('belief_onnx', args.belief)
    if args.stockfish != 'off':
        overrides.setdefault('eval_mode', 'stockfish')
        overrides.setdefault('sf_path', args.stockfish)
    cfg = for_method(args.method, **overrides)
    print(f"[bot] cfg: tracker_prior={getattr(cfg, 'tracker_prior', 0)} keep_top={getattr(cfg, 'tracker_keep_top', 0)} "
          f"tracker_park={int(getattr(cfg, 'tracker_park', 0) or 0)} win_cap={int(getattr(cfg, 'win_cap', 0) or 0)} "
          f"terminal={int(getattr(cfg, 'terminal_value', 0) or 0)} crisk={getattr(cfg, 'capture_risk_mode', 'table')}/{getattr(cfg, 'capture_risk', 0)} "
          f"conv={getattr(cfg, 'conversion_mode', 0)} Tw={getattr(cfg, 'belief_temp_weight', 0)} score_cap={args.score_cap or getattr(cfg, 'score_cap', 1536)} "
          f"book={getattr(cfg, 'opening_book', 0)} admit={getattr(cfg, 'round_admission', 0)} tm={getattr(cfg, 'tm_profile', 'v16')} "
          f"rep_win={int(getattr(cfg, 'rep_win_tax', 0) or 0)} "
          f"enum=bnb{int(getattr(cfg, 'tracker_bnb', 0) or 0)}/merge{int(getattr(cfg, 'tracker_park_merge', 0) or 0)}"
          f"/pmin{int(getattr(cfg, 'tracker_prior_min', PRIOR_MIN_S))}/cap{int(getattr(cfg, 'tracker_cap', 0) or 0)}"
          f"/bl{int(getattr(cfg, 'tracker_backlog', 0) or 0)}/w{int(getattr(cfg, 'tracker_weight_mode', 0) or 0)}"
          f"x{getattr(cfg, 'tracker_weight_lambda', 0.0)}",
          file=sys.stderr, flush=True)  # v16/v17: proof in the arena stderr of which knobs are live
    score_cap = int(args.score_cap or getattr(cfg, 'score_cap', 1536) or 1536)
    if float(getattr(cfg, 'sf_raw', 1.0) or 0.0) <= 0:
        os.environ['FOW_SF_RAW'] = '0'  # Dec 8 (#13): keep python-chess as the engine transport for this process
    base = float(header[1])
    tracker = make_tracker(args.tracker, side, int(getattr(cfg, 'tracker_cap', 0) or 0) or args.cap,
                           args.seed, tracker_budget(base),
                           park=int(getattr(cfg, 'tracker_park', 0) or 0))
    if hasattr(tracker, 'set_enum_knobs'):
        tracker.set_enum_knobs(bnb=int(getattr(cfg, 'tracker_bnb', 0) or 0),
                               park_merge=int(getattr(cfg, 'tracker_park_merge', 0) or 0),
                               backlog=int(getattr(cfg, 'tracker_backlog', 0) or 0),
                               weight_mode=int(getattr(cfg, 'tracker_weight_mode', 0) or 0),
                               weight_lambda=float(getattr(cfg, 'tracker_weight_lambda', 0.0) or 0.0))
    prior_min = int(getattr(cfg, 'tracker_prior_min', PRIOR_MIN_S))
    weighter = None if args.no_belief else make_weighter(args.belief, side)
    if weighter is not None:
        weighter.topk = cfg.belief_topk > 0
        weighter.topk_random = int(cfg.belief_topk_random)
    if weighter is not None:
        # Dec 9: name the backend + file. The ZIP stages whatever --checkpoint
        # make_submission got at checkpoints/v1/belief.onnx, so 'ON' alone could
        # not tell the planes model (checkpoints/v1, Nov 23) from capmark.
        print(f'[bot] belief weighting: ON ({type(weighter).__name__}, {args.belief})',
              file=sys.stderr, flush=True)
    if cfg.eval_mode == 'stockfish':
        # Start the engine during init (15 s allowed, ~0.4 s needed) so the
        # first move pays nothing and the banner is in the handshake stderr.
        try:
            from bot.cpp_search import get_searcher
            from bot.sf_search import get_sf_searcher
            get_sf_searcher(cfg.sf_path, fallback=get_searcher(),
                            threads=cfg.sf_threads, nodes_table=cfg.sf_nodes,
                            depth_cap=cfg.sf_depth_cap)
        except Exception as error:
            print(f'[bot] eval: handcrafted (stockfish init error: {error})',
                  file=sys.stderr, flush=True)
    rng = np.random.default_rng(args.seed)
    print('ready', flush=True)

    tracker_seconds = 0.0  # spent on observations since our last move
    recent_ucis = []  # our last few moves, for the oscillation discourager
    set_endgame_terms(cfg.endgame_terms > 0)
    set_piece_exposure(cfg.piece_exposure)
    set_kernel_toggles(cfg)
    repeat_counts = {}  # (observation, uci) -> times played (draw steering)
    last_value = 0.0    # planner's aggregate value of our last move (cp)
    last_observation = ''
    our_move_count = 0
    for raw in sys.stdin:
        line = raw.strip()
        if len(line) == 64 and set(line) <= OBSERVATION_CHARACTERS:
            last_observation = line
            started = time.monotonic()
            # Belief state first, so a large S can be capped by likelihood
            # instead of uniformly (the uniform cap dropped the true board in
            # 28/92 v4+ games; with the prior, 16/92 — truth-in-S 92->97%).
            if weighter is not None:
                try:
                    weighter.observe(line)
                    if (cfg.tracker_prior > 0 and tracker.size() >= prior_min
                            and hasattr(weighter, 'log_marginals')
                            and hasattr(tracker, 'set_prior')):
                        try:   # the cap prior is optional: never let it cost the belief
                            tracker.set_prior(weighter.log_marginals(), keep_top=float(cfg.tracker_keep_top))
                        except Exception as error:
                            print(f'[bot] cap prior skipped ({error})', file=sys.stderr, flush=True)
                except Exception as error:
                    print(f'[bot] belief state failed ({error}); weighting OFF',
                          file=sys.stderr, flush=True)
                    weighter = None
            tracker.update(line)
            tracker_seconds += time.monotonic() - started
            continue
        try:
            remaining = float(line)
        except ValueError:
            continue
        if tracker.current is None:
            return
        legal = tracker.legal_moves()
        if not legal:
            return  # nothing to play; the referee will adjudicate
        worlds = tracker.worlds()
        log_weights, belief_info = None, {}
        if weighter is not None and len(worlds) > 1:
            try:
                started = time.monotonic()
                worlds, log_weights, belief_info = weighter.score_worlds(
                    worlds, rng, max_scored=score_cap)
                belief_info['score_s'] = time.monotonic() - started
            except Exception as error:  # fail open: never cost the move
                print(f'[bot] world scoring failed ({error}); uniform this turn',
                      file=sys.stderr, flush=True)
                worlds, log_weights = tracker.worlds(), None
        plies_played = 2 * our_move_count + (0 if side else 1)
        # Two belief temperatures (Dec 8, CANDIDATES #4): the K-world SAMPLE
        # keeps belief_temp (T=1 wins decisions); the weights that reach the
        # aggregate / veto / breadth use belief_temp_weight (T=2-3 wins
        # calibration by +1 nat on 3228 decisions). Both get the same
        # plausibility and opening-prior terms. 0 = one array, as before.
        t_w = float(getattr(cfg, 'belief_temp_weight', 0.0) or 0.0)
        agg_log_weights = None
        if log_weights is not None and t_w > 0 and t_w != cfg.belief_temp:
            agg_log_weights = np.asarray(log_weights, dtype=float) / t_w
        if log_weights is not None and cfg.belief_temp != 1.0:
            # Calibrated temperature (configs.belief_temp): the raw capmark
            # weights are overconfident on real replays.
            log_weights = np.asarray(log_weights, dtype=float) / cfg.belief_temp

        def finish_weights(lw):
            if lw is not None and cfg.plaus_temp > 0:
                lw = add_plausibility(lw, worlds, side, cfg)
            if cfg.opening_prior > 0 and len(worlds) > 1:
                from bot.opening_prior import add_opening_prior
                base = lw if lw is not None else np.zeros(len(worlds))
                lw = add_opening_prior(base, worlds, plies_played, cfg.opening_alpha)
            return lw
        log_weights = finish_weights(log_weights)
        if agg_log_weights is not None:
            agg_log_weights = finish_weights(agg_log_weights)
        score_seconds = belief_info.get('score_s', 0.0)
        tm_profile = getattr(cfg, 'tm_profile', 'v16') or 'v16'
        if tm_profile != 'v16':
            try:  # Dec 8 (CANDIDATES #11): lane D 'front' / lane E 'endgame' schedules
                from bot.timeman import budget_for as budget_for_profile
                move_budget = budget_for_profile(remaining, increment, plies_played, tm_profile, MOVE_CAP)
            except Exception as error:
                print(f'[bot] timeman failed ({error}); v16 schedule', file=sys.stderr, flush=True)
                move_budget = budget_for(remaining, increment)
        else:
            move_budget = budget_for(remaining, increment)
        budget = max(0.1, min(move_budget - tracker_seconds - score_seconds,
                              0.5 * remaining))
        if our_move_count < 5:
            # Opening cap: arena logs showed 10-13 s burned per move on plies
            # 1-10 (tiny |S|, nothing at stake), leaving rounds=1 through the
            # middlegame where games are decided. Save it for later.
            if cfg.opening_cap > 0:
                budget = min(budget, cfg.opening_cap)
        # Low-|S| cap (v7.1, after a 34 s opening move vs Instructors): when
        # the tracker is near-certain of the board, a full depth-7 deep
        # schedule on 1-2 worlds can blow tens of seconds for little gain.
        # Perfect/near-perfect info needs far less wall time.
        s_now = tracker.size() if hasattr(tracker, 'size') else len(worlds)
        if s_now <= 4:
            budget = min(budget, 4.0)
        # Oscillation discourager: undoing any of our last 4 moves costs
        # 80/40/27/20 cp — the arena showed 2-cycles sailing past a
        # last-move-only penalty (king dances, piece shuffles burning tempi).
        extra = {}
        # Draw steering by game state (Dec 3): clearly losing by our own
        # evaluation -> repetition is our friend (threefold = half a point
        # instead of a loss), so the reversal discourager is OFF and the
        # repetition tax below flips to a bonus. Top teams draw 7-14% of
        # games, we drew ~1%.
        losing = last_value < -300.0
        for age, prior in enumerate(reversed(recent_ucis) if not losing else ()):
            reverse = prior[2:4] + prior[:2]
            for mv in legal:
                if mv.uci()[:4] == reverse:
                    extra[mv] = max(extra.get(mv, 0.0), 80.0 / (age + 1))
        # Repetition steering (audit #6): the referee draws on threefold
        # repetition, which the tracker cannot see. Replaying a move we
        # already played under the IDENTICAL observation is how our shuffle
        # cycles manifest — tax each recurrence harder than the last.
        # Dec 8 (CANDIDATES #15): when clearly WINNING a repetition throws half
        # a point (od1dv534: Qh4-h8-h4 at +600), so the tax is rep_win_tax per
        # recurrence instead of 70.
        winning = last_value > float(getattr(cfg, 'rep_win_value', 300.0) or 300.0)
        rep_tax = (float(getattr(cfg, 'rep_win_tax', 0.0) or 0.0) if winning else 0.0) or 70.0
        for mv in legal:
            seen = repeat_counts.get((last_observation, mv.uci()), 0)
            if seen:
                extra[mv] = (-70.0 * seen if losing
                             else max(extra.get(mv, 0.0), rep_tax * seen))
        # Fog SEE hedge for captures (Dec 4, bot/capture_risk.py): P(hidden
        # recapture | destination exposure in OUR observation) x capturer value.
        # Conversion mode (Dec 8, CANDIDATES #3): the belief-weighted material
        # lead picks this turn's risk appetite (lam / risk_cap / capture_risk).
        cfg_turn = cfg
        if float(getattr(cfg, 'conversion_mode', 0.0) or 0.0) > 0:
            try:
                from bot.conversion import apply_conversion, describe as describe_conv, material_lead
                lead = material_lead(worlds, agg_log_weights if agg_log_weights is not None else log_weights, side)
                cfg_turn = apply_conversion(cfg, lead)
                note = describe_conv(lead, cfg, cfg_turn)
                if note:
                    print('[bot] ' + note, file=sys.stderr, flush=True)
            except Exception as error:
                print(f'[bot] conversion failed ({error})', file=sys.stderr, flush=True)
                cfg_turn = cfg
        if cfg_turn.capture_risk > 0:
            try:
                mode = getattr(cfg_turn, 'capture_risk_mode', 'table') or 'table'
                if mode != 'table':
                    # Dec 8 (CANDIDATES #1): belief mass of a HIDDEN attacker on the
                    # landing square over the top scored worlds, instead of the
                    # exposure table that carries no information in our games.
                    from bot.capture_risk import risk_penalties
                    crisk = risk_penalties(last_observation, side, legal, worlds,
                                           agg_log_weights if agg_log_weights is not None else log_weights,
                                           cfg_turn)
                else:
                    from bot.capture_risk import capture_risk_penalties
                    crisk = capture_risk_penalties(last_observation, side, legal, worlds, cfg_turn.capture_risk)
                for mv, cp in crisk.items():
                    extra[mv] = extra.get(mv, 0.0) + cp
                big = [f'{mv.uci()}-{cp:.0f}' for mv, cp in crisk.items() if cp >= 100]
                if big:
                    print('[bot] crisk ' + ' '.join(big), file=sys.stderr, flush=True)
            except Exception as error:
                print(f'[bot] capture risk failed ({error})', file=sys.stderr, flush=True)
        # One-move opening book (Dec 4, corpus): every 1900+ bot opens 1.d4;
        # as black 1...c6 scores 72% vs e4 / 56% vs d4 for 1800+ players while
        # our 1...Nf6 went 25% / 36% in arena v12 (black 5-11-2). Arena-only.
        # Dec 8 (CANDIDATES #7/#8, bot/opening_book.py): observation-keyed
        # table to ply book_max_ply when opening_book >= 2; the one-move book
        # (1.d4 / 1...c5) at 1. Fail-open to the inline one-move book.
        book = None
        if cfg.opening_book > 0:
            try:
                from bot.opening_book import book_move
                book = book_move(plies_played + 1, last_observation, legal, side, cfg)
            except Exception as error:
                print(f'[bot] opening book failed ({error})', file=sys.stderr, flush=True)
                book = None
                if our_move_count == 0:
                    want = 'd2d4' if side else 'c7c5'
                    book = next((mv for mv in legal if mv.uci() == want), None)
        if book is not None:
            uci, diag = book.uci(), {'book': book.uci(), 'completed_rounds': 0, 'value': 0.0}
            print(f'[bot] book {uci} k={plies_played + 1}', file=sys.stderr, flush=True)
        else:
            plan_kwargs = {}
            if agg_log_weights is not None:
                plan_kwargs['agg_log_weights'] = agg_log_weights
            uci, diag = plan_move(
                worlds, legal, side, cfg_turn, budget, rng,
                danger_index=0 if tracker.danger() else None,
                log_weights=log_weights, extra_penalties=extra,
                ply=getattr(weighter, 'ply', our_move_count * 2), **plan_kwargs)
            if float(getattr(cfg, 'audit', 0.0) or 0.0) > 0:
                try:  # Dec 8 (CANDIDATES #12): one line that shows what reached the aggregate
                    from bot.planner import format_audit
                    line = format_audit(diag)
                    if line:
                        print('[bot] audit ' + line, file=sys.stderr, flush=True)
                except Exception:
                    pass
        # The move goes on the wire BEFORE bookkeeping (audit #3): at low
        # clock, record_move on a 100k-world set must not cost the game.
        print('move ' + uci, flush=True)
        last_value = diag.get('value', last_value)
        if weighter is not None and hasattr(weighter, 'record_move'):
            try:
                weighter.record_move(uci)  # capmark ViewTracker needs our moves
            except Exception as error:
                print(f'[bot] belief record_move failed ({error}); weighting OFF',
                      file=sys.stderr, flush=True)
                weighter = None
        recent_ucis = (recent_ucis + [uci])[-4:]
        repeat_counts[(last_observation, uci)] = \
            repeat_counts.get((last_observation, uci), 0) + 1
        our_move_count += 1
        tracker.record_move(chess.Move.from_uci(uci))
        if hasattr(tracker, 'time_budget'):
            tracker.time_budget = tracker_budget(remaining)
        size = tracker.size() if hasattr(tracker, 'size') else 1
        risk = diag.get('risk', {})
        print(f'[bot] ply move={uci} rounds={diag["completed_rounds"]} '
              f'cpp={1 if diag.get("cpp") else 0} '
              f'clock={remaining:.1f} worlds={len(worlds)} tracker={tracker_seconds:.2f}s '
              f'S_after={size} scored={belief_info.get("scored", 0)}{"/topk" if belief_info.get("topk") else ""} '
              f'risk_floor={risk.get("floor", 0):.3f} '
              f'allowed={risk.get("allowed", "?")}/{risk.get("legal", "?")} '
              f'{diag.get("sf") or ""} '
              f'{("breadth=%dw/%dms" % (diag["breadth"]["worlds"], diag["breadth"]["ms"])) if diag.get("breadth") else ""}',
              file=sys.stderr, flush=True)
        tracker_seconds = 0.0


if __name__ == '__main__':
    try:
        main()
    finally:
        # The Stockfish I/O thread is non-daemon; without an explicit quit the
        # process would never exit after the game (or after a crash).
        try:
            from bot.sf_search import close_sf
            close_sf()
        except Exception:
            pass

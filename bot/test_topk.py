"""Belief-guided world selection: vectorised capmark scores equal score_boards(), the
selection keeps the danger world first and the most believed worlds."""
import sys, json, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, chess
from bot.beliefs import make_weighter
from bot.entry import make_tracker

def _state_with_big_S(min_s=3000):
    # replay a corpus game as BLACK until |S| is large
    for path in sorted(glob.glob('local_games/arena_bulk/*.json'))[:40]:
        g = json.load(open(path, encoding='utf-8')); f = g['frames']
        side = False
        tracker = make_tracker('exact', side, None, 0, 1.5)
        weighter = make_weighter('belief/B_capmark_int8.onnx', side)
        for i in range(len(f) - 1):
            tracker.update(f[i]['black']); weighter.observe(f[i]['black'])
            ours = (f[i]['ply'] % 2 == 0) == side
            if ours:
                if tracker.size() >= min_s:
                    return tracker, weighter
                mv = f[i + 1]['move']; tracker.record_move(chess.Move.from_uci(mv)); weighter.record_move(mv)
    raise SystemExit('no large-S position found in the first 40 corpus games')

def test_score_fields_matches_score_boards():
    tracker, weighter = _state_with_big_S()
    worlds = tracker.worlds(); n = len(worlds)
    fields = tracker.dump_fields(); assert fields.shape == (n, 11), fields.shape
    rng = np.random.default_rng(0)
    raw = sorted(int(i) for i in rng.choice(n, size=min(300, n), replace=False))
    boards = [worlds[worlds.lazy_index(r)] for r in raw]
    a = weighter.score_boards(boards)
    b = weighter.score_fields(fields)[np.array(raw)]
    assert np.allclose(a, b, atol=1e-6), (a[:5], b[:5])
    print(f'ok: score_fields == score_boards on {len(raw)} of {n} worlds')

def test_topk_selection():
    tracker, weighter = _state_with_big_S()
    worlds = tracker.worlds(); n = len(worlds)
    rng = np.random.default_rng(1)
    boards, lw, info = weighter.score_worlds(worlds, rng, max_scored=512)
    assert info.get('topk') and len(boards) == 512 and info['all_scored'] == n, info
    assert boards[0].board_fen() == worlds[0].board_fen()          # danger world stays first
    scores = weighter.score_fields(tracker.dump_fields())
    top = np.sort(scores)[::-1][:512 - 128 - 1]
    assert np.sort(lw)[::-1][:50].min() >= top[:50].min() - 1e-9     # the best worlds are kept
    weighter.topk = False
    boards2, lw2, info2 = weighter.score_worlds(worlds, rng, max_scored=512)
    assert not info2.get('topk') and len(boards2) == 512
    print(f'ok: top-k selection over {n} worlds keeps danger first and the most believed worlds; top mass {info["top_mass"]:.2f} vs random {512/n:.2f}')

if __name__ == '__main__':
    test_score_fields_matches_score_boards()
    test_topk_selection()
    print('all top-k tests passed')

#!/usr/bin/env python3
"""New tracker build == reference build (default: tracker/cpp/fowtrack_base.dll,
the v17 binary), both UNCAPPED and untimed, on real arena games: identical
world sets after every update until |S| passes --stop. Each build is loaded in
its own process (FOW_DLL) and the per-update world-set hashes are compared.

    python tracker/test_enum_exact.py --index ../FogOfWar/local_games/arena_ours/index.json --games 30
"""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent


def worker(dll_games):
    import chess, numpy as np
    sys.path.insert(0, str(ROOT))
    from tracker.cpp_tracker import CppTracker
    from tracker.enum_bench import dump
    out = []
    for path, side, stop in dll_games:
        frames = json.loads(Path(path).read_text())['frames']
        name = 'white' if side else 'black'
        t = CppTracker(side, cap=0, time_budget=0.0)
        turn = True
        for i in range(len(frames) - 1):
            t.update(frames[i][name])
            f = dump(t)
            f = f[np.lexsort(f.T[::-1])]
            out.append(hashlib.sha1(f.tobytes()).hexdigest()[:16] + f':{len(f)}')
            if len(f) > stop:
                break
            mv = chess.Move.from_uci(frames[i + 1]['move'])
            if turn == side:
                t.record_move(mv)
            turn = not turn
        out.append('|')
    return out


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        print(json.dumps(worker(json.loads(sys.stdin.read()))))
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', required=True)
    ap.add_argument('--games', type=int, default=30)
    ap.add_argument('--stop', type=int, default=300_000)
    ap.add_argument('--ref', default=str(ROOT / 'tracker/cpp/fowtrack_base.dll'))
    ap.add_argument('--new', default=str(ROOT / 'tracker/cpp/fowtrack.dll'))
    a = ap.parse_args()
    ix = json.loads(Path(a.index).read_text())[:a.games]
    jobs = [(str(Path(a.index).parent / f"{m['id']}.json"), m['our_side'] == 'white', a.stop) for m in ix]
    res = {}
    for tag, dll in (('ref', a.ref), ('new', a.new)):
        env = dict(os.environ, FOW_DLL=dll)
        p = subprocess.run([sys.executable, __file__, '--worker'], input=json.dumps(jobs), env=env,
                           capture_output=True, text=True, check=True)
        res[tag] = json.loads(p.stdout)
    assert len(res['ref']) == len(res['new']), (len(res['ref']), len(res['new']))
    bad = [i for i, (x, y) in enumerate(zip(res['ref'], res['new'])) if x != y]
    assert not bad, f'{len(bad)} updates differ, first {res["ref"][bad[0]]} vs {res["new"][bad[0]]}'
    sizes = [int(x.split(':')[1]) for x in res['ref'] if x != '|']
    print(f'ok: identical uncapped world sets on {len(sizes)} updates of {len(jobs)} arena games (max |S| {max(sizes)})')

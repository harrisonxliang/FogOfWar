#!/usr/bin/env python3
"""Where does the truth rank at the cut that loses it? (plain prior cut, ft_probe)
    python tracker/enum_probe.py ID:side [ID:side ...]"""
import ctypes as C, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chess, numpy as np
from tracker.cpp_tracker import CppTracker, fields_from_board
from bot.beliefs import CapmarkWeighter
from tracker.enum_bench import true_row, dump
from referee import FowBoard
D = Path('../FogOfWar/local_games/arena_ours')
for spec in sys.argv[1:]:
    gid, sd = spec.split(':'); side = sd == 'w'; name = 'white' if side else 'black'
    frames = json.loads((D / f'{gid}.json').read_text())['frames']
    t = CppTracker(side, cap=100_000, time_budget=1.5, park=100_000)
    L = t.lib
    L.ft_set_probe.argtypes = [C.c_void_p, C.POINTER(C.c_ulonglong)]
    L.ft_probe.argtypes = [C.c_void_p, C.POINTER(C.c_double)]
    w = CapmarkWeighter('belief/B_capmark_int8.onnx', side)
    true = FowBoard(); was = True; out = []
    for i in range(len(frames) - 1):
        obs = frames[i][name]; w.observe(obs)
        if t.size() >= 5000: t.set_prior(w.log_marginals(), keep_top=0.85)
        L.ft_set_probe(t.handle, fields_from_board(true))
        t.update(obs)
        pr = (C.c_double * 4)(); L.ft_probe(t.handle, pr)
        inS = bool((dump(t) == true_row(true)).all(axis=1).any())
        if was and not inS:
            n, present, above, cut = list(pr)
            out.append(f'ply {i}: children {int(n)} truth-in-children {int(present)} rank {int(above)} '
                       f'({above / max(n, 1):.0%} from top) cut {int(cut)}')
        was = inS
        mv = chess.Move.from_uci(frames[i + 1]['move'])
        if true.turn == side:
            w.record_move(mv.uci()); t.record_move(mv)
        true.push(mv)
    print(spec, *out, sep='\n   ')

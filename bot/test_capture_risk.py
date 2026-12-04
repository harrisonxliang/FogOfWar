import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chess
from bot.capture_risk import exposure_from_obs, capture_risk_penalties, _bucket

def test_exposure_counts():
    obs = ['?'] * 64
    # white queen on d1 sees its lines; make d1..d8 file seen-empty except d8 holds a black rook
    for sq in range(64): obs[sq] = '?'
    obs[chess.D1] = 'Q'
    for sq in (chess.D2, chess.D3, chess.D4, chess.D5, chess.D6, chess.D7): obs[sq] = '-'
    obs[chess.D8] = 'r'
    obs = ''.join(obs)
    # exposure of d8 for a white piece landing there: knight squares around d8 unseen (b7, c6, e6, f7) = 4;
    # rank 8 squares a8..c8 and e8..h8 unseen (7); diagonals c7, b6, a5 / e7, f6, g5, h4 unseen (7);
    # file below d8: d7 seen empty ... d1 seen Q (own piece blocks) -> 0; pawn squares (rank 9) none.
    ex = exposure_from_obs(obs, True, chess.D8, {'N', 'B', 'R', 'Q', 'P'})
    assert ex == 4 + 7 + 7, ex
    # without enemy knights/bishops: only rook/queen lines (7) count
    assert exposure_from_obs(obs, True, chess.D8, {'R'}) == 7
    assert _bucket(0) == 0 and _bucket(2) == 1 and _bucket(4) == 2 and _bucket(7) == 3 and _bucket(18) == 4
    print('ok: exposure from observation')

def test_penalties_only_on_risky_captures():
    board = chess.Board(None)
    board.set_piece_at(chess.D1, chess.Piece.from_symbol('Q'))
    board.set_piece_at(chess.E1, chess.Piece.from_symbol('K'))
    board.set_piece_at(chess.D8, chess.Piece.from_symbol('r'))
    board.set_piece_at(chess.H8, chess.Piece.from_symbol('k'))
    board.turn = chess.WHITE
    obs = ['?'] * 64
    obs[chess.D1] = 'Q'; obs[chess.E1] = 'K'; obs[chess.D8] = 'r'
    for sq in (chess.D2, chess.D3, chess.D4, chess.D5, chess.D6, chess.D7): obs[sq] = '-'
    obs = ''.join(obs)
    legal = [chess.Move(chess.D1, chess.D8), chess.Move(chess.D1, chess.D2), chess.Move(chess.E1, chess.E2)]
    pen = capture_risk_penalties(obs, chess.WHITE, legal, [board], 1.0)
    assert set(pen) == {chess.Move(chess.D1, chess.D8)}, pen
    # the world holds only a black rook -> inventory {'R'}: 7 unseen rank squares -> bucket 3 (5-7);
    # QUEEN x rook (class 'm'): P = 0.156 -> 0.156 x 900 x 0.8 cp at scale 1
    cp = pen[chess.Move(chess.D1, chess.D8)]
    assert abs(cp - 0.156 * 900 * 0.8) < 1e-6, cp
    assert capture_risk_penalties(obs, chess.WHITE, legal, [board], 0.0) == {}
    print('ok: capture-risk penalties (captures only, table lookup, scale 0 = off)')

if __name__ == '__main__':
    test_exposure_counts()
    test_penalties_only_on_risky_captures()
    print('all capture-risk tests passed')

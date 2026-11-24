"""
Fast, vectorised 2048 engine.

A board is stored as tile EXPONENTS in a uint8 array of shape (N, 4, 4):
0 = empty, 1 = tile 2, 2 = tile 4, ..., 11 = tile 2048, up to 15 = 32768.
N is the number of games played in parallel.

Moves follow the original notebook exactly:
  action 0 = up, 1 = left, 2 = right, 3 = down
  a move = slide, merge equal neighbours left-to-right (a merged tile cannot
  merge again in the same move), slide again.
After a valid move a new tile appears in a random empty cell:
  a 2 with probability 0.9, a 4 with probability 0.1.

Speed trick (from fast C++ 2048 solvers): one row = 4 cells x 4 bits = 16 bits,
so there are only 65,536 possible rows. We precompute "row after sliding left"
for all of them once; every move is then a table lookup.
"""
import numpy as np

UP, LEFT, RIGHT, DOWN = 0, 1, 2, 3
ACTION_NAMES = ["up", "left", "right", "down"]
MAX_EXP = 15


def _slide_left(cells):
    """Original algorithm on one row of exponents: cover_up -> merge -> cover_up."""
    tiles = [c for c in cells if c]
    out, score, merges, i = [], 0, 0, 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            new = min(tiles[i] + 1, MAX_EXP)       # cap: a 65536 tile cannot be stored
            out.append(new)
            score += 2 ** (tiles[i] + 1)           # game score = value of the new tile
            merges += 1
            i += 2
        else:
            out.append(tiles[i])
            i += 1
    out += [0] * (4 - len(out))
    return out, score, merges


def _build_tables():
    n = 1 << 16
    codes = np.arange(n, dtype=np.uint32)
    rows = np.stack([(codes >> 12) & 15, (codes >> 8) & 15, (codes >> 4) & 15, codes & 15], 1).astype(np.uint8)
    left_code = np.zeros(n, np.uint16)
    left_score = np.zeros(n, np.int32)
    left_merges = np.zeros(n, np.int8)
    for c in range(n):
        out, s, m = _slide_left(rows[c].tolist())
        left_code[c] = (out[0] << 12) | (out[1] << 8) | (out[2] << 4) | out[3]
        left_score[c] = s
        left_merges[c] = m
    rev = ((codes & 15) << 12) | (((codes >> 4) & 15) << 8) | (((codes >> 8) & 15) << 4) | ((codes >> 12) & 15)
    right_code = rev[left_code[rev]].astype(np.uint16)   # mirror, slide left, mirror back
    right_score = left_score[rev]
    right_merges = left_merges[rev]
    return rows, left_code, left_score, left_merges, right_code, right_score, right_merges


ROWS, L_CODE, L_SCORE, L_MERGES, R_CODE, R_SCORE, R_MERGES = _build_tables()
L_CHANGED = L_CODE != np.arange(1 << 16)
R_CHANGED = R_CODE != np.arange(1 << 16)


def _row_codes(b):
    """(N,4,4) exponents -> (N,4) 16-bit row codes."""
    b = b.astype(np.uint32)
    return (b[..., 0] << 12) | (b[..., 1] << 8) | (b[..., 2] << 4) | b[..., 3]


def all_moves(b):
    """
    Apply all four moves to every board at once.
    Returns next boards (4,N,4,4), score gained (4,N), number of merges (4,N),
    and legal (4,N) = the move changes the board.
    """
    rc = _row_codes(b)                      # rows, for left/right
    cc = _row_codes(b.transpose(0, 2, 1))   # columns, for up/down
    nxt = np.empty((4,) + b.shape, np.uint8)
    nxt[LEFT] = ROWS[L_CODE[rc]]
    nxt[RIGHT] = ROWS[R_CODE[rc]]
    nxt[UP] = ROWS[L_CODE[cc]].transpose(0, 2, 1)
    nxt[DOWN] = ROWS[R_CODE[cc]].transpose(0, 2, 1)
    score = np.stack([L_SCORE[cc].sum(1), L_SCORE[rc].sum(1), R_SCORE[rc].sum(1), R_SCORE[cc].sum(1)])
    merges = np.stack([L_MERGES[cc].sum(1), L_MERGES[rc].sum(1), R_MERGES[rc].sum(1), R_MERGES[cc].sum(1)]).astype(np.int32)
    legal = np.stack([L_CHANGED[cc].any(1), L_CHANGED[rc].any(1), R_CHANGED[rc].any(1), R_CHANGED[cc].any(1)])
    return nxt, score, merges, legal


def legal_moves(b):
    """(N,4,4) -> (N,4) bool, cheaper than all_moves when only legality is needed."""
    rc = _row_codes(b)
    cc = _row_codes(b.transpose(0, 2, 1))
    return np.stack([L_CHANGED[cc].any(1), L_CHANGED[rc].any(1), R_CHANGED[rc].any(1), R_CHANGED[cc].any(1)], 1)


def spawn(b, rng, mask=None):
    """Add one random tile (2 w.p. 0.9, 4 w.p. 0.1) to a random empty cell, in place."""
    n = b.shape[0]
    idx = np.arange(n) if mask is None else np.flatnonzero(mask)
    if idx.size == 0:
        return b
    flat = b.reshape(n, 16)
    sub = flat[idx]
    keys = rng.random(sub.shape)
    keys[sub != 0] = -1.0                       # only empty cells can be chosen
    cell = keys.argmax(1)
    ok = keys[np.arange(idx.size), cell] >= 0   # board had at least one empty cell
    val = np.where(rng.random(idx.size) < 0.9, 1, 2).astype(np.uint8)
    flat[idx[ok], cell[ok]] = val[ok]
    return b


def new_games(n, rng):
    b = np.zeros((n, 4, 4), np.uint8)
    spawn(b, rng)
    spawn(b, rng)
    return b


def to_values(b):
    """Exponents -> real tile values (for printing)."""
    return np.where(b > 0, 2 ** b.astype(np.int64), 0)

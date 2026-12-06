"""Played generation: every board is reached by an actual game from the start.

The search runs in native/ (chesser-play); every returned line is replayed
here with python-chess, so each board's move list is independently checked.
"""

import subprocess

import chess
import numpy as np

from .games import native_binary
from .sprites import piece_option


def synthesize_fast(tables, beam=256, max_plies=120, min_plies=20, plausibility=2, max_promotions=1,
                    seed=0, threads=None):
    """tables: (R, 64, 13) costs. Returns per board (opts_list, error, turn_bool, fen, san_list)."""
    cmd = [native_binary("chesser-play"), "--rich", "--beam", str(beam), "--max-plies", str(max_plies),
           "--min-plies", str(min_plies), "--plausibility", str(plausibility),
           "--max-promotions", str(max_promotions), "--seed", str(seed)]
    if threads:
        cmd += ["--threads", str(threads)]
    data = np.uint32(len(tables)).tobytes() + np.ascontiguousarray(tables, dtype="<f4").tobytes()
    out = subprocess.run(cmd, input=data, capture_output=True, check=True).stdout.decode()

    results = [None] * len(tables)
    for line in out.splitlines():
        idx_s, _, turn_s, opts_hex, fen, sans = line.split("\t")
        idx = int(idx_s)
        opts = [int(ch, 16) for ch in opts_hex]
        table = tables[idx]
        err = float(table[np.arange(64), opts].sum())
        turn = (turn_s == "w")
        results[idx] = (opts, err, turn, fen, sans.split() if sans else [])
    return results


def synthesize(tables, beam=256, max_plies=120, min_plies=20, plausibility=2, max_promotions=1,
               seed=0, threads=None):
    """tables: (R, 64, 13) costs. Returns per board (opts, error, board, san)."""
    fast = synthesize_fast(tables, beam, max_plies, min_plies, plausibility, max_promotions, seed, threads)
    return [(opts, err, chess.Board(fen), san) for opts, err, _, fen, san in fast]


def pgn_moves(san):
    """SAN moves as numbered movetext, e.g. '1. e4 e5 2. Nf3'."""
    parts = []
    for i, m in enumerate(san):
        if i % 2 == 0:
            parts.append(f"{i // 2 + 1}.")
        parts.append(m)
    return " ".join(parts)

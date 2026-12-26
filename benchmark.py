# -*- coding: utf-8 -*-
"""
20-round alternating-color benchmark tournament for Anti-Reversi AI.

Note on rules:
    In Anti-Reversi (reversed Othello), FEWER discs at game end WINS.
    In this engine: COLOR_BLACK = -1, COLOR_WHITE = 1, COLOR_NONE = 0.
"""
import argparse
import time
import numpy as np

import ai
import ai_baseline
from ai import COLOR_BLACK, COLOR_WHITE


# Zero-based (color, row, column). Names show the moves in board notation.
OPENINGS = [
    ("Natural Opening", []),
    ("d3 e3", [(-1, 2, 3), (1, 2, 4)]),
    ("d3 c3", [(-1, 2, 3), (1, 2, 2)]),
    ("d3 c5", [(-1, 2, 3), (1, 4, 2)]),
    ("d3 e3 f4 g3", [(-1, 2, 3), (1, 2, 4), (-1, 3, 5), (1, 2, 6)]),
    ("d3 e3 f3", [(-1, 2, 3), (1, 2, 4), (-1, 2, 5)]),
    ("d3 c3 c4", [(-1, 2, 3), (1, 2, 2), (-1, 3, 2)]),
    ("d3 c5 b6 c3", [(-1, 2, 3), (1, 4, 2), (-1, 5, 1), (1, 2, 2)]),
    ("d3 c5 e6", [(-1, 2, 3), (1, 4, 2), (-1, 5, 4)]),
    ("d3 c3 b3", [(-1, 2, 3), (1, 2, 2), (-1, 2, 1)]),
]


def make_initial_board():
    board = np.zeros((8, 8), dtype=np.int64)
    board[3, 3] = board[4, 4] = COLOR_WHITE
    board[3, 4] = board[4, 3] = COLOR_BLACK
    return board


def apply_opening(opening_prefix):
    board = make_initial_board()
    col = COLOR_BLACK
    moves_played = 0
    for step, (color, row, column) in enumerate(opening_prefix or (), 1):
        if color != col:
            raise ValueError(f"Opening step {step}: expected color {col}, got {color}")
        rows, cols, count = ai.nb_find_moves(board, np.int64(col), np.int32(8), ai.DIRS)
        if (row, column) not in zip(rows[:count], cols[:count]):
            raise ValueError(f"Opening step {step}: illegal move {(row, column)} for {col}")
        board, _ = ai.nb_do_move_hash(
            board, np.int32(row), np.int32(column), np.int64(col),
            np.int32(8), ai.DIRS, 0, ai.ZOBRIST
        )
        col = -col
        moves_played += 1
    return board, col, moves_played


def play_match(first_cls, second_cls, opening_prefix=None, time_limit=1.0):
    """Play a single full game. Returns (first_discs, second_discs, moves_played)."""
    board, col, moves_played = apply_opening(opening_prefix)
    first_bot = first_cls(8, COLOR_BLACK, time_limit)
    second_bot = second_cls(8, COLOR_WHITE, time_limit)
    passed = False

    while True:
        mr, mc, cnt = ai.nb_find_moves(board, np.int64(col), np.int32(8), ai.DIRS)
        if cnt == 0:
            if passed:
                break
            passed = True
            col = -col
            continue

        passed = False
        bot = first_bot if col == COLOR_BLACK else second_bot
        bot.go(board.copy())

        if bot.candidate_list:
            move = bot.candidate_list[-1]
        else:
            move = (int(mr[0]), int(mc[0]))

        board, _ = ai.nb_do_move_hash(
            board, np.int32(move[0]), np.int32(move[1]), np.int64(col),
            np.int32(8), ai.DIRS, 0, ai.ZOBRIST
        )
        moves_played += 1
        col = -col

    first_discs = int(np.sum(board == COLOR_BLACK))
    second_discs = int(np.sum(board == COLOR_WHITE))
    return first_discs, second_discs, moves_played


def run_tournament(time_limit=1.0, num_openings=None):
    selected = OPENINGS if num_openings is None else OPENINGS[:num_openings]
    total_rounds = len(selected) * 2

    print("=" * 72)
    print(f"  Anti-Reversi Tournament: ai (Optimized) vs ai_baseline  [t={time_limit}s]")
    print("=" * 72)

    ai_wins = 0
    base_wins = 0
    draws = 0
    ai_total_discs = 0
    base_total_discs = 0

    round_num = 0
    t_start = time.time()

    for name, prefix in selected:
        # Game A: ai plays Black (-1), ai_baseline plays White (+1)
        round_num += 1
        t0 = time.time()
        d1, d2, nm = play_match(ai.AI, ai_baseline.AI, prefix, time_limit)
        ai_total_discs += d1
        base_total_discs += d2
        if d1 < d2:
            ai_wins += 1
            winner = "ai [WIN]"
        elif d2 < d1:
            base_wins += 1
            winner = "ai_baseline [WIN]"
        else:
            draws += 1
            winner = "Draw"
        print(f"R{round_num:02d} [{name:22s}] ai={d1:2d} vs base={d2:2d} ({nm}m, {time.time()-t0:.1f}s) -> {winner}", flush=True)

        # Game B: ai_baseline plays Black (-1), ai plays White (+1)
        round_num += 1
        t0 = time.time()
        d1, d2, nm = play_match(ai_baseline.AI, ai.AI, prefix, time_limit)
        base_total_discs += d1
        ai_total_discs += d2
        if d2 < d1:
            ai_wins += 1
            winner = "ai [WIN]"
        elif d1 < d2:
            base_wins += 1
            winner = "ai_baseline [WIN]"
        else:
            draws += 1
            winner = "Draw"
        print(f"R{round_num:02d} [{name:22s}] base={d1:2d} vs ai={d2:2d} ({nm}m, {time.time()-t0:.1f}s) -> {winner}", flush=True)

    points_ai = ai_wins + 0.5 * draws
    points_base = base_wins + 0.5 * draws
    undefeated = ai_wins + draws

    print("=" * 72)
    print(f"DONE in {time.time()-t_start:.1f}s ({total_rounds} games):")
    print(f"  ai Wins / Draws / Losses : {ai_wins} / {draws} / {base_wins}")
    print(f"  Undefeated Rate          : {undefeated}/{total_rounds} ({undefeated/total_rounds*100:.1f}%)")
    print(f"  Score (W=1, D=0.5)       : ai {points_ai:.1f} vs baseline {points_base:.1f}")
    print(f"  Total Discs (lower=best) : ai {ai_total_discs} vs baseline {base_total_discs} (Diff: {base_total_discs - ai_total_discs:+d})")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Anti-Reversi AI benchmark tournament.")
    parser.add_argument("--time-limit", type=float, default=1.0, help="Per-move timeout passed to AI (default: 1.0s)")
    parser.add_argument("--openings", type=int, default=None, help="Limit number of opening pairs to run (max: 10)")
    args = parser.parse_args()
    run_tournament(time_limit=args.time_limit, num_openings=args.openings)

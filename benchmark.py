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


# 10 classic opening configurations (each played twice: Black & White swapped)
OPENINGS = [
    ("Natural Opening", []),
    ("Parallel Opening (d3)", [(1, 2, 4), (-1, 2, 3)]),
    ("Diagonal Opening (f5)", [(1, 2, 4), (-1, 4, 5)]),
    ("Orthogonal Opening (c5)", [(1, 2, 4), (-1, 4, 2)]),
    ("Trap Opening (f3)", [(1, 2, 4), (-1, 3, 5), (1, 4, 2), (-1, 2, 5)]),
    ("Tiger Opening", [(1, 3, 2), (-1, 2, 2)]),
    ("Rose Opening", [(1, 2, 3), (-1, 2, 2), (1, 4, 2)]),
    ("Cow Opening", [(1, 4, 5), (-1, 5, 5)]),
    ("Center Starve Opening", [(1, 3, 2), (-1, 2, 3), (1, 4, 5)]),
    ("Perimeter Challenge", [(1, 2, 4), (-1, 3, 5), (1, 4, 2)]),
]


def make_initial_board():
    board = np.zeros((8, 8), dtype=np.int64)
    board[3, 3] = -1
    board[3, 4] = 1
    board[4, 3] = 1
    board[4, 4] = -1
    return board


def play_match(first_cls, second_cls, opening_prefix=None, time_limit=1.0):
    """Play a single full game. Returns (first_discs, second_discs, moves_played)."""
    board = make_initial_board()
    first_bot = first_cls(8, 1, time_limit)
    second_bot = second_cls(8, -1, time_limit)

    col = 1
    passed = False
    moves_played = 0

    if opening_prefix:
        for p_col, pr, pc in opening_prefix:
            board, _ = ai.nb_do_move_hash(
                board, np.int32(pr), np.int32(pc), np.int64(p_col),
                np.int32(8), ai.DIRS, 0, ai.ZOBRIST
            )
            col = -p_col
            moves_played += 1

    while True:
        mr, mc, cnt = ai.nb_find_moves(board, np.int64(col), np.int32(8), ai.DIRS)
        if cnt == 0:
            if passed:
                break
            passed = True
            col = -col
            continue

        passed = False
        bot = first_bot if col == 1 else second_bot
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

    first_discs = int(np.sum(board == 1))
    second_discs = int(np.sum(board == -1))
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
        # Game A: ai moves first (+1), ai_baseline moves second (-1)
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

        # Game B: ai_baseline moves first (+1), ai moves second (-1)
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

import unittest

import numpy as np

import ai
import benchmark


class OpeningTests(unittest.TestCase):
    def test_first_move_matches_book(self):
        board, color, count = benchmark.apply_opening([])
        self.assertEqual((color, count), (-1, 0))
        key = ai.nb_hash(board, color, 8, ai.ZOBRIST, ai.ZOBRIST_SIDE)
        bot = ai.AI(8, color, 1.0)
        bot.go(board)
        self.assertEqual(set(bot.candidate_list), {(2, 3), (3, 2), (4, 5), (5, 4)})
        self.assertEqual(bot.candidate_list[-1], ai.OPENING_BOOK[key])

    def test_all_openings(self):
        positions = set()
        for name, prefix in benchmark.OPENINGS:
            with self.subTest(name=name):
                board, color, count = benchmark.apply_opening(prefix)
                self.assertEqual(count, len(prefix))
                self.assertEqual(np.count_nonzero(board), 4 + count)
                self.assertEqual(color, 1 if count % 2 else -1)
                self.assertNotIn(board.tobytes(), positions)
                for turns in range(4):
                    rotated = np.rot90(board, turns)
                    positions.add(rotated.tobytes())
                    positions.add(rotated.T.tobytes())

    def test_wrong_turn_and_illegal_move(self):
        with self.assertRaisesRegex(ValueError, "step 1: expected color"):
            benchmark.apply_opening([(1, 2, 4)])
        with self.assertRaisesRegex(ValueError, "step 1: illegal move"):
            benchmark.apply_opening([(-1, 2, 4)])
        with self.assertRaisesRegex(ValueError, "step 2: illegal move"):
            benchmark.apply_opening([(-1, 3, 2), (1, 2, 3)])


if __name__ == "__main__":
    unittest.main()

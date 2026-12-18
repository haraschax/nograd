"""Independent evaluator. Only this file knows the minimax values."""
import unittest
from functools import lru_cache

from duels import train

MASKS = (7, 56, 448, 73, 146, 292, 273, 84)


@lru_cache(None)
def value(me, them):
    if any(them & m == m for m in MASKS):
        return -1
    free = 511 ^ (me | them)
    if not free:
        return 0
    return max(-value(them, me | (1 << i)) for i in range(9) if free & (1 << i))


def audit(policy):
    seen = set()

    def visit(x, o, x_turn):
        if (x, o) in seen or (x | o) == 511:
            return
        if any(x & m == m or o & m == m for m in MASKS):
            return
        seen.add((x, o))
        board = "".join("X" if x & (1 << i) else "O" if o & (1 << i) else "."
                        for i in range(9))
        move = policy[board]
        if move not in range(9) or board[move] != ".":
            raise ValueError(f"illegal move {move} on {board}")
        me, them = (x, o) if x_turn else (o, x)
        if -value(them, me | (1 << move)) != value(me, them):
            raise ValueError(f"suboptimal move {move} on {board}")
        for i, cell in enumerate(board):
            if cell == ".":
                if x_turn:
                    visit(x | (1 << i), o, False)
                else:
                    visit(x, o | (1 << i), True)

    visit(0, 0, True)
    return len(seen)


class TestDuels(unittest.TestCase):
    def test_all_positions(self):
        for seed in (0, 1, 42, 99):
            with self.subTest(seed=seed):
                policy, changes = train(seed)
                self.assertEqual(changes[-1], 0)
                self.assertLessEqual(len(changes), 10)
                self.assertEqual(len(policy), 4520)
                self.assertEqual(audit(policy), 4520)

    def test_detects_missed_win(self):
        policy, _ = train(0)
        policy["XX.OO...."] = 8
        with self.assertRaisesRegex(ValueError, "suboptimal"):
            audit(policy)


if __name__ == "__main__":
    unittest.main()

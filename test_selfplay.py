"""Independent bitboard oracle, used only after training."""
from functools import lru_cache
import unittest

from selfplay import choose, train

FULL = 511
WINS = (7, 56, 448, 73, 146, 292, 273, 84)


@lru_cache(None)
def value(us, them):
    if any(them & mask == mask for mask in WINS):
        return -1
    if us | them == FULL:
        return 0
    return max(-value(them, us | bit) for bit in empty(us, them))


def empty(us, them):
    return [1 << i for i in range(9) if not (us | them) & (1 << i)]


def reachable():
    pending = [(0, 0)]
    seen = set()
    while pending:
        us, them = pending.pop()
        if (us, them) in seen or us | them == FULL:
            continue
        if any(them & mask == mask for mask in WINS):
            continue
        seen.add((us, them))
        pending.extend((them, us | bit) for bit in empty(us, them))
    return seen


class PolicyTest(unittest.TestCase):
    def test_all_positions(self):
        states = reachable()
        self.assertEqual(len(states), 4520)
        for seed in range(10):
            with self.subTest(seed=seed):
                hidden, weights, epochs = train(seed)
                for us, them in states:
                    board = tuple(((us >> i) & 1) - ((them >> i) & 1)
                                  for i in range(9))
                    bit = 1 << choose(board, hidden, weights)
                    self.assertIn(bit, empty(us, them), board)
                    self.assertEqual(-value(them, us | bit), value(us, them), board)
                print(f"seed {seed}: {epochs} generations, {len(states)} optimal moves")

    def test_budget(self):
        with self.assertRaises(RuntimeError):
            train(0, max_epochs=0)

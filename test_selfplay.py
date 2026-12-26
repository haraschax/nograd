"""Independent bitboard referee. Never imported by selfplay.py."""

from functools import lru_cache

import selfplay

WINS = (7, 56, 448, 73, 146, 292, 273, 84)
positions = {}


@lru_cache(None)
def referee(me, other):
    if any(other & mask == mask for mask in WINS):
        return -1
    if me | other == 511:
        return 0
    scores = {
        i: -referee(other, me | (1 << i))
        for i in range(9)
        if not (me | other) & (1 << i)
    }
    x, o = (me, other) if me.bit_count() == other.bit_count() else (other, me)
    board = tuple(1 if x >> i & 1 else 2 if o >> i & 1 else 0 for i in range(9))
    positions[board] = scores
    return max(scores.values())


def test_all():
    referee(0, 0)
    assert len(positions) == 4520
    for seed in range(10):
        dna, rounds, units = selfplay.compile_dna(seed)
        choices = selfplay.predict(dna, list(positions))
        assert len(choices) == 4520
        errors = [
            b
            for b, i in zip(positions, choices)
            if positions[b].get(i) != max(positions[b].values())
        ]
        print(seed, rounds, units, len(errors), errors[:1])
        assert not errors


if __name__ == "__main__":
    test_all()

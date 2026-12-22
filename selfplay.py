"""A compact self-play policy. No saved opponents or optimal move labels."""
import argparse
from functools import lru_cache
from random import Random

import numpy as np

LINES = ((0,1,2), (3,4,5), (6,7,8), (0,3,6), (1,4,7), (2,5,8),
         (0,4,8), (2,4,6))
GRID = np.arange(9).reshape(3, 3)
TRANSFORMS = [tuple(map(int, np.rot90(g, k).flat))
              for g in (GRID, GRID.T) for k in range(4)]


@lru_cache(None)
def canonical(board):
    return min((tuple(board[i] for i in perm), perm) for perm in TRANSFORMS)


def advance(board, move):
    # In the moving player's frame, own pieces are +1 and opponent pieces -1.
    child = list(board)
    child[move] = 1
    if any(child[a] == child[b] == child[c] == 1 for a, b, c in LINES):
        return 1
    if 0 not in child:
        return 0
    return canonical(tuple(-x for x in child))[0]


def positions():
    todo = [(0,) * 9]
    graph = {}
    while todo:
        board = todo.pop()
        if board in graph:
            continue
        edges = {i: advance(board, i) for i, x in enumerate(board) if not x}
        graph[board] = edges
        todo.extend(x for x in edges.values() if isinstance(x, tuple))
    return graph


def features(board, hidden):
    x = np.eye(3)[np.array(board) + 1].ravel()
    h = np.maximum(x @ hidden, 0)
    return h / np.linalg.norm(h)


def choose(board, hidden, weights):
    key, perm = canonical(board)
    scores = features(key, hidden) @ weights
    return perm[int(np.argmax(np.where(np.array(key) == 0, scores, -np.inf)))]


def train(seed, max_epochs=500):
    rng = np.random.default_rng(seed)
    order = Random(seed)
    hidden = rng.standard_normal((27, 256))
    weights = rng.standard_normal((256, 9)) * 0.01
    graph = positions()
    boards = sorted(graph, key=lambda b: b.count(0))
    vectors = {b: features(b, hidden) for b in boards}

    for epoch in range(1, max_epochs + 1):
        # Freeze the current player for one generation. Each alternative
        # first move is followed by that same player on BOTH sides.
        results = {}
        contests = []
        for b in boards:
            edges = graph[b]
            score = vectors[b] @ weights
            actual = max(edges, key=score.__getitem__)
            outcomes = {m: -results[t] if isinstance(t, tuple) else t
                        for m, t in edges.items()}
            results[b] = outcomes[actual]
            best = max(outcomes.values())
            good = [m for m in edges if outcomes[m] == best]
            bad = [m for m in edges if outcomes[m] < best]
            if bad:
                contests.append((vectors[b], good, bad))

        # A paired additive mutation raises the strongest successful move
        # and suppresses the strongest inferior one. Ties need no ordering.
        order.shuffle(contests)
        changes = 0
        for h, good, bad in contests:
            score = h @ weights
            winner = max(good, key=score.__getitem__)
            loser = max(bad, key=score.__getitem__)
            gap = score[winner] - score[loser]
            if gap < 0.05:
                delta = (0.1 - gap) * 0.5 * h
                weights[:, winner] += delta
                weights[:, loser] -= delta
                changes += 1
        if not changes:
            return hidden, weights, epoch
    raise RuntimeError("No stable policy within the epoch budget")


def play(hidden, weights):
    board = [0] * 9
    for turn in range(9):
        if turn % 2:
            move = choose(tuple(-x for x in board), hidden, weights)
        else:
            while True:
                key = input("Your move (1-9): ").strip()
                if len(key) == 1 and key in "123456789" and board[int(key)-1] == 0:
                    move = int(key) - 1
                    break
        board[move] = -1 if turn % 2 else 1
        cells = ["X" if x == 1 else "O" if x else str(i+1)
                 for i, x in enumerate(board)]
        for start in (0, 3, 6):
            print(" ".join(cells[start:start+3]))
        if any(board[a] == board[b] == board[c] == board[move] for a, b, c in LINES):
            print(cells[move], "wins")
            return
    print("Draw")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args()
    if args.play:
        with np.load("organic_dna.npz", allow_pickle=False) as policy:
            play(policy["hidden"], policy["weights"])
        raise SystemExit
    hidden, weights, epochs = train(args.seed)
    np.savez("organic_dna.npz", hidden=hidden, weights=weights)
    print(f"Stable after {epochs} generations")

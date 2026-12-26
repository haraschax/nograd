"""Self-play on symmetry classes. No move tables, gradient or game-tree search at inference."""

from functools import lru_cache
from itertools import combinations

import numpy as np

LINES = [
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
]
GRID = np.arange(9).reshape(3, 3)
PERMS = [tuple(np.rot90(g, k).flat) for g in (GRID, GRID.T) for k in range(4)]


@lru_cache(None)
def canon(board):
    return min((tuple(board[i] for i in p), p) for p in PERMS)


def step(board, move):
    player = 1 + (9 - board.count(0)) % 2
    after = board[:move] + (player,) + board[move + 1 :]
    if any(all(after[i] == player for i in line) for line in LINES):
        return 1
    if not 0 in after:
        return 0
    return canon(after)[0]


def graph():
    edges = {}
    todo = [(0,) * 9]
    while todo:
        b = todo.pop()
        if b in edges:
            continue
        edges[b] = {i: step(b, i) for i, v in enumerate(b) if v == 0}
        todo.extend(c for c in edges[b].values() if isinstance(c, tuple))
    return edges


def evolve(seed):
    rng = np.random.default_rng(seed)
    edges = graph()
    genes = {b: rng.choice(list(m)) for b, m in edges.items()}

    # A mutant changes one move. Play the remainder against the frozen
    # parent on both sides. Only strictly better mutations survive.
    def finish(child):
        sign = 1
        while isinstance(child, tuple):
            sign = -sign
            child = edges[child][genes[child]]
        return sign * child

    boards = list(edges)
    for generation in range(10):
        offspring = genes.copy()
        allowed = np.zeros((len(edges), 9), bool)
        for row, b in enumerate(boards):
            scores = {i: finish(c) for i, c in edges[b].items()}
            best = max(scores.values())
            winners = [i for i in scores if scores[i] == best]
            allowed[row, winners] = True
            if genes[b] not in winners:
                offspring[b] = rng.choice(winners)
        if genes == offspring:
            return np.array(boards), allowed, generation + 1
        genes = offspring
    raise RuntimeError("unstable population")


def compile_dna(seed):
    boards, allowed, rounds = evolve(seed)
    rng = np.random.default_rng(seed)
    dna = np.zeros((3, 129, 128))
    a, b, c = dna
    # First layer detects same-colour pairs on a line.
    col = 32
    for line in LINES:
        for i, j in combinations(line, 2):
            for mark in (1, 2):
                a[[3 * i + mark, 3 * j + mark], col] = 1
                a[-1, col] = -1
                col += 1
    x = np.zeros((len(boards), 128))
    x[:, :27] = np.eye(3)[boards].reshape(-1, 27)
    h = np.maximum(x @ a[:-1] + a[-1], 0)
    x += h / np.sqrt(h.var(1, keepdims=True) + 1e-5)
    x[:, 27:32] = 0
    x = np.column_stack((x, np.ones(len(x))))
    w = np.zeros((129, 9))
    best = len(x)
    for epoch in range(60):
        for i in rng.permutation(len(x)):
            scores = x[i] @ w
            bad = np.argmax(np.where(~allowed[i], scores, -np.inf))
            good = np.argmax(np.where(allowed[i], scores, -np.inf))
            gap = scores[good] - scores[bad]
            if gap < 1:
                delta = (1 - gap) * x[i] / (2 * (x[i] @ x[i]))
                w[:, good] += delta
                w[:, bad] -= delta
        scores = x @ w
        margin = np.where(allowed, scores, -np.inf).max(1) - np.where(
            ~allowed, scores, -np.inf
        ).max(1)
        errors = np.flatnonzero(margin < 0.01)
        if len(errors) < best:
            best = len(errors)
            keep = w.copy(), errors
        if best <= 35:
            break
    w, errors = keep
    if len(errors) > 38:
        raise ValueError("Residual bank full")
    # Layer 2 captures rare exceptions with exact board matches.
    # Both layer norms shift inactive channels by the same value.
    # Subtract the inactive channel 118 to restore the input coordinates.
    for j, row in enumerate(errors, 80):
        b[np.arange(9) * 3 + boards[row], j] = 1
        b[118, j] = -9
        b[-1, j] = -8.5
        w[j, np.flatnonzero(allowed[row])[0]] = 10
    w[118] = -w[:-1].sum(0)
    c[:, -9:] = w
    c[-1, -9:] += 100
    return dna.astype(np.float32), rounds, len(errors)


def predict(dna, boards):
    import torch
    from batch_arena import MUTATION_PARAMS_SIZE, Players

    canonical, perms = zip(*(canon(tuple(board)) for board in boards))
    batch = torch.tensor(np.array(canonical))
    out = []
    for chunk in batch.split(64):
        n = len(chunk)
        player = Players(
            dict(
                dna=torch.from_numpy(dna).reshape(1, -1).expand(n, -1),
                scales_mutation=torch.zeros(n, 6 * MUTATION_PARAMS_SIZE),
            )
        )
        moves = player.play(chunk, test=True).argmax(1)
        out.extend(moves.tolist())
    return [int(p[i]) for p, i in zip(perms, out)]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    dna, rounds, exceptions = compile_dna(args.seed)
    np.save("selfplay.npy", dna)
    print(f"Saved selfplay.npy after {rounds} rounds ({exceptions} residual units)")

"""Unseeded (1 + lambda) evolution for tic-tac-toe. No model files or solver."""
import argparse
import json
import random
from functools import lru_cache
from pathlib import Path

EMPTY = "." * 9
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6),
         (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


@lru_cache(None)
def winner(board):
    for a, b, c in LINES:
        if board[a] == board[b] == board[c] != ".":
            return board[a]
    return None


def turn(board):
    return "X" if board.count("X") == board.count("O") else "O"


@lru_cache(None)
def children(board):
    """Legal one-ply transitions. A finished game has no children."""
    if winner(board):
        return ()
    mark = turn(board)
    return tuple((i, board[:i] + mark + board[i + 1:])
                 for i, cell in enumerate(board) if cell == ".")


def positions():
    # Give rare positions equal exposure, without computing values or labels.
    seen = {EMPTY}
    queue = [EMPTY]
    for board in queue:
        for _, child in children(board):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return [board for board in queue if children(board)]


def rollout(board, gene, dna):
    """Use the mutant's first move, then play both sides with the parent."""
    mark = turn(board)
    while True:
        board = children(board)[gene][1]
        if not children(board):
            result = winner(board)
            if result is None:
                return 0
            return 1 if result == mark else -1
        gene = dna[board]


def train(seed):
    rng = random.Random(seed)
    boards = positions()
    # A gene indexes the available moves, so mutation cannot make an illegal move.
    dna = {b: rng.randrange(len(children(b))) for b in boards}
    changes = []
    while True:
        rng.shuffle(boards)
        replaced = 0
        for board in boards:
            parent = dna[board]
            best = parent
            fitness = rollout(board, parent, dna)
            for mutant in range(len(children(board))):
                if mutant == parent or fitness == 1:
                    continue
                score = rollout(board, mutant, dna)
                if score > fitness:
                    best, fitness = mutant, score
            if best != parent:
                dna[board] = best
                replaced += 1
        changes.append(replaced)
        if not replaced:
            return {b: children(b)[i][0] for b, i in dna.items()}, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    moves, changes = train(args.seed)
    print(f"{len(moves)} positions, replacements per sweep: {changes}")
    if args.output:
        args.output.write_text(json.dumps(moves, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

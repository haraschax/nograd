# Learning to play perfect tic-tac-toe without gradient descent
Less than 1% of the biomass of all life is of organisms that have any neurons at all. That means over 99% of all life learns with DNA-replication + mutation alone. However, no modern ML techniques look anything like this. That should change. This repo can produce a perfect tic-tac-toe player in ~300 lines of code using DNA-like learning. There is no optimizer, no gradients, and no loss function. It is more robust, conceptually simpler, and far more beautiful than conventional ML techniques to solve tic-tac-toe.

## Results
A few dozen training runs look like this:
![Screenshot from 2024-06-27 20-27-58](https://github.com/haraschax/nograd/assets/6804392/289e2d43-4dca-4dc2-be43-d1a7c1fd97c2)
When playing perfectly against a perfect player, games should last 9 moves. As you can see the DNA-based players learn to play 9 moves quite quickly. And training tends to converge at similar speed.



## How to use

To train a tic-tac-toe player just run (can be visualized with tensorboard):
```
./batch_arena.py
```

To play against one of the players from the population you just trained:
```
./play.py
```
![Screenshot from 2024-06-27 20-47-01](https://github.com/haraschax/nograd/assets/6804392/cdedd0d5-75d1-4a63-bb73-b464409dcde0)

To play against a perfect player that was trained classically:
```
./play.py --perfect
```


## Hacks still to fix
- 20% of the population is hardcoded to be a perfect player, without that convergence is not reliable
- The architecture is handcoded and arbitrary, that should ideally also be learned


## Unseeded mutation duels (CPU, Python standard library)

Run `python3 duels.py --seed 0 --output /tmp/moves.json` to train from scratch.
Run `python3 -m unittest -v test_duels` for a separate exhaustive check.
The JSON maps a nine-character board (row-major, X starts, dots are empty)
to a zero-based square. For example, the move on `XX.OO....` is 2.

This experiment uses a table of genes in place of the neural genome. It
needs no saved DNA, perfect moves, pretrained opponents or training labels.
Each gene starts as a random legal move. Each sweep shuffles the playable
boards across all depths. At a board the parent competes with single-gene
mutants, one for each alternative move. Both sides then use the current
parent until the game ends. Replace the parent only for a strictly better
terminal outcome (win beats draw beats loss). Ties keep the old gene.

Why it stabilizes: once play with fewer empty squares is optimal, each
duel at the next depth measures the true result of choosing that move.
After one sweep the one-empty boards are optimal, after two the two-empty
boards are also optimal, and so on. Nine sweeps suffice, plus at most one
to detect no replacements. This relies on complete state coverage and
independent genes. It does not establish convergence for shared weights.

To reproduce the 100-seed check, run from the repository root:

```python
from collections import Counter
from test_duels import audit, train

counts = Counter()
for seed in range(100):
    policy, changes = train(seed)
    assert audit(policy) == len(policy) == 4520
    assert changes[-1] == 0
    counts[len(changes)] += 1
print(counts)
```

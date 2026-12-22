# Learning to play perfect tic-tac-toe without gradient descent
Less than 1% of the biomass of all life is of organisms that have any neurons at all. That means over 99% of all life learns with DNA-replication + mutation alone. However, no modern ML techniques look anything like this. That should change. This repo can produce a perfect tic-tac-toe player in ~300 lines of code using DNA-like learning. There is no optimizer, no gradients, and no loss function. It is more robust, conceptually simpler, and far more beautiful than conventional ML techniques to solve tic-tac-toe.

## Results
A few dozen training runs look like this:
![Screenshot from 2024-06-27 20-27-58](https://github.com/haraschax/nograd/assets/6804392/289e2d43-4dca-4dc2-be43-d1a7c1fd97c2)
When playing perfectly against a perfect player, games should last 9 moves. As you can see the DNA-based players learn to play 9 moves quite quickly. And training tends to converge at similar speed.



## Unseeded CPU experiment (issue #2)

With Python 3.10+ and NumPy installed, run:

```sh
python selfplay.py --seed 0
python selfplay.py --play
python -m unittest -v test_selfplay
```

The first command writes a neural policy to `organic_dna.npz`. The second
lets you play X against it in the terminal. This file is separate from the
original GPU experiment's pickle checkpoints.

Training starts with random weights. Rotations and reflections share one
input, and the side about to move always sees its own marks as +1. A fixed
random ReLU layer feeds nine move scores. In each generation, every legal
first move competes by playing out the rest of the game with the frozen
policy on both sides. The trainer caches those continuations from shorter
games to longer ones. It updates the output weights to separate better
moves from worse ones using a margin rule, without backpropagation.

A generation with no updates means the policy cannot improve by changing
one move at any position. Starting at the last turn and working backwards,
each continuation then has the optimal outcome. The separate test checks
that argument with a bitboard minimax solver on all 4,520 playable positions
for seeds 0 through 9. The solver never supplies training labels.

This is an alternative trainer. It enumerates positions during training
and does not establish convergence for the original genetic algorithm.

## How to use the original GPU experiment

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

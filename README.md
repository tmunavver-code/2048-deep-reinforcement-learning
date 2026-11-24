# 2048 Deep Reinforcement Learning (PyTorch port + fixes)

A neural network that learns to play 2048 through self-play, using Q-learning with a convolutional network. This repo started from an existing TensorFlow 1 project and was ported to PyTorch, parallelised for GPU training on Kaggle, and extended with a second, improved training algorithm. Full write-up, from the basics to the implementation details, is in [`2048_RL_Study_Notes.pdf`](2048_RL_Study_Notes.pdf).

## Watch it play

<p align="center">
<img src="My Results/game_improved.gif">
</p>

## What's here

* **Two trained agents, same network, two training algorithms:**
  * `original` — a faithful replica of the original project's training algorithm and schedules.
  * `improved` — the same network, with a target network, Double DQN, a replay buffer, Huber loss, Adam, and an epsilon floor added on top.
* Both were trained for 200,000 games on Kaggle's 2x T4 GPUs and evaluated greedily on 1,000 fresh games.

## 2048 Game
2048 is a single-player sliding block puzzle game designed by Italian web developer Gabriele Cirulli. The game's objective is to slide numbered tiles on a grid to combine them to create a tile with the number 2048; however, you can keep playing the game, creating tiles with larger numbers.

2048 is played on a gray 4x4 grid, with numbered tiles that slide smoothly when a player moves them using the four arrow keys. Every turn, a new tile will randomly appear in an empty spot on the board with a value of either 2 or 4. Tiles slide as far as possible in the chosen direction until they are stopped by either another tile or the edge of the grid. If two tiles of the same number collide while moving, they merge into a tile with the total value of the two tiles that collided. The resulting tile cannot merge with another tile again in the same move.

The game is won when a tile with a value of 2048 appears on the board, hence the name. Play can continue past that point to reach higher scores. The game ends when the player has no legal moves left.

## Reinforcement Learning
Reinforcement learning (RL) is an area of machine learning concerned with how an agent should take actions in an environment to maximize cumulative reward. Here, the agent is the network, the environment is the 2048 board, and the reward comes from the score gained and the highest tile reached on each move.

## Network Architecture
![](Architecture/Architecture.JPG)

Two convolution branches (1x2 and 2x1 kernels, matched to how tiles merge horizontally and vertically) feed a second convolution layer each, are concatenated, and go through two fully connected layers to output 4 Q-values, one per move. 1,975,556 parameters in total.

## Deep Learning Framework
* **PyTorch** (originally TensorFlow 1)

## Results

Greedy evaluation of each final network on 1,000 new games (no exploration), against a random-move baseline:

| | Random | Original | Improved |
|---|---|---|---|
| Mean score | 1,089 | 11,796 | **15,229** |
| Median score | 1,052 | 11,090 | **15,194** |
| Games reaching 1024 | 0% | 51.2% | **77.5%** |
| Games reaching 2048 | 0% | 3.7% | **17.6%** |
| Best tile seen in training | - | 4096 | 4096 |
| Best score seen in training | - | 48,960 | 47,816 |

The improved agent scores 29% higher on average and reaches the 2048 tile about 4.8x as often. Digging into the training logs showed why the original plateaus around game 25,000: its epsilon schedule hits 0 by game ~10,003 (no floor, so exploration stops completely), and its learning-rate staircase decay drops below 1e-6 by game ~54,000 — the network is effectively frozen for most of the run. The improved agent's target network, replay buffer and epsilon floor avoid both problems and keep improving through all 200,000 games.

### Training curves

<p align="center">
<img src="My Results/training_curves.png">
</p>

*Average score per 50 games, share of games reaching 2048, and smoothed training loss, for both agents.*

### Reach rates by tile

<p align="center">
<img src="My Results/evaluation_tiles.png">
</p>

### A finished game (improved agent)

<p align="center">
<img src="My Results/game_improved_final.png" width="260">
</p>

**Caveats:** each agent was trained once, with one random seed. Neither run reproduced the original project's reported best score of 59,724; the best score seen here was 48,960.

## Code
* `Code/` - the original 2048 game logic and TensorFlow notebooks this project started from.
* Kaggle training notebook (vectorized NumPy game engine, PyTorch agents, parallel self-play, evaluation and plotting) - see the study notes PDF for the full breakdown.

## Based on
This project started from [navjindervirdee/2048-deep-reinforcement-learning](https://github.com/navjindervirdee/2048-deep-reinforcement-learning) (MIT licence, see [`LICENSE`](LICENSE)), which trained the original TensorFlow version of this network. This repo ports that network to PyTorch, adds a parallel GPU training pipeline, and introduces the improved training algorithm and results above.

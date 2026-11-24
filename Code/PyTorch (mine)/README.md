# My PyTorch training code

The code I wrote to port this project to PyTorch and train it on Kaggle's 2x T4 GPUs. `2048_dqn_kaggle.ipynb` is the notebook to upload and run on Kaggle; it writes out the four `.py` files below with `%%writefile` and runs them. They're also included here directly for easy reading/review.

* `game2048.py` - vectorized 2048 game engine (NumPy), handles thousands of boards at once using precomputed row-move lookup tables.
* `agents.py` - the network (same architecture as the original, 1,975,556 parameters) and two agents: `original` (replica of this repo's training algorithm) and `improved` (target network, Double DQN, replay buffer, Huber loss, Adam, epsilon floor).
* `train.py` - the training loop, reward function, replay buffer, evaluation, and epsilon/learning-rate schedules for both agents.
* `report.py` - plotting and results tables from the training logs (used to generate the graphs in the main README and in `2048_RL_Study_Notes.pdf`).
* `build_nb.py` - generates `2048_dqn_kaggle.ipynb` from the files above.

See [`2048_RL_Study_Notes.pdf`](../../2048_RL_Study_Notes.pdf) for the full explanation of how this works, start to finish.

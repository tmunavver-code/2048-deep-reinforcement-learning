import json
from pathlib import Path

K = Path("/tmp/kaggle")
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


def writefile(name):
    code(f"%%writefile {name}\n" + (K / name).read_text())


md("""
# 2048 deep reinforcement learning on Kaggle (2 × T4 GPUs)

This notebook trains the 2048 Deep-Q-Network from
[navjindervirdee/2048-deep-reinforcement-learning](https://github.com/navjindervirdee/2048-deep-reinforcement-learning) (MIT licence),
ported to PyTorch, and runs **two experiments at the same time, one per GPU**:

| GPU | Run | What it is |
|---|---|---|
| `cuda:0` | **original** | The notebook's algorithm, step for step: same network, reward, labels, RMSProp, learning-rate decay, epsilon schedule, 6000-sample memory |
| `cuda:1` | **improved** | Same network and same reward, but textbook DQN fixes: replay buffer, target network, Double DQN, Huber loss, Adam, illegal moves masked, correct game-over targets, epsilon floor |

No dataset is needed: reinforcement learning creates its own training data by playing games.

**Speed-up:** the original plays one game at a time, so the GPU waits on Python for every single move.
Here each run plays 256 games in parallel and evaluates all 256 boards in one GPU call. The game engine uses
lookup tables (a 4-cell row is only 16 bits, so all 65,536 rows are precomputed) and was checked move-for-move
against the original notebook's functions.

## How to run
1. Kaggle → **Create → New Notebook → File → Import Notebook**, and upload this `.ipynb`.
2. Right-hand panel → **Session options → Accelerator → GPU T4 x2**. Internet can stay off.
3. Optional: change the settings in the next cell.
4. For the long run, use **Save Version → Save & Run All (Commit)**. That runs in the background, even with
   your laptop closed, for up to 12 hours. An interactive session can be stopped when it sits idle, so
   only use it for the quick test.
5. When it finishes, open the saved version → **Output** tab → download `2048_results.zip`
   (logs, plots, trained weights, GIFs, results table).

Before the long run, the notebook does a ~4-minute **smoke test** of both runs, including saving and
resuming a checkpoint on the GPU, so problems show up early.
""")

code("""
# ---------------- settings (the only cell you normally need to edit) ----------------
RUN_HOURS   = 10.0      # time limit for EACH training run (a Kaggle session stops at 12 h)
EPISODES    = 200_001   # games per run, like the original notebook; a run stops at whichever limit comes first
ENVS        = 256       # games played in parallel inside each run
EVAL_GAMES  = 1000      # greedy games used to evaluate each trained model
SMOKE_TEST  = True      # ~4-minute test of both runs before the long one
RESUME_FROM = {"original": "", "improved": ""}   # e.g. "/kaggle/input/<earlier-version>/runs/original"
""")

code("""
import os, sys, json, time, shutil, subprocess
from pathlib import Path
import torch

if shutil.which("nvidia-smi"):
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
n_gpu = torch.cuda.device_count()
print("PyTorch", torch.__version__, "| GPUs visible:", n_gpu)
if n_gpu >= 2:
    DEVICES = {"original": "cuda:0", "improved": "cuda:1"}
elif n_gpu == 1:
    DEVICES = {"original": "cuda:0", "improved": "cuda:0"}
    print("Only one GPU: both runs will share it (slower). Pick 'GPU T4 x2' in Session options.")
else:
    DEVICES = {"original": "cpu", "improved": "cpu"}
    print("WARNING: no GPU found. Turn on 'GPU T4 x2' in Session options, otherwise this will be very slow.")
print("Devices:", DEVICES)
Path("runs").mkdir(exist_ok=True)
""")

md("""
## The code
The next four cells write the project's Python files into the working folder:

* `game2048.py`: the vectorised game engine (moves, merges, new tiles, legal moves)
* `agents.py`: the Q-network (same architecture as the original) and the two learning rules
* `train.py`: the training loop, logging, checkpoints, resume and evaluation
* `report.py`: plots, the results table and a GIF of the bot playing
""")
writefile("game2048.py")
writefile("agents.py")
writefile("train.py")
writefile("report.py")

md("""
## Sanity checks
* The left-move example from the study notes must give exactly the expected board and a score of 24.
* The network must have exactly 1,975,556 weights, like the original.
* A random-move player is evaluated as a baseline to compare the trained agents against.
""")
code("""
import numpy as np
import game2048 as G, report
from agents import QNet, count_parameters, encode

board = np.array([[2, 2, 4, 0], [0, 2, 0, 2], [4, 4, 4, 4], [2, 0, 0, 4]])
exps = np.where(board > 0, np.log2(np.maximum(board, 1)), 0).astype(np.uint8)[None]
nxt, score, merges, legal = G.all_moves(exps)
print("left move:\\n", G.to_values(nxt[G.LEFT, 0]), "\\nscore", score[G.LEFT, 0], "| merges", merges[G.LEFT, 0])
assert G.to_values(nxt[G.LEFT, 0]).tolist() == [[4, 4, 0, 0], [4, 0, 0, 0], [8, 8, 0, 0], [2, 4, 0, 0]]
assert score[G.LEFT, 0] == 24 and merges[G.LEFT, 0] == 4

net = QNet().to(DEVICES["original"])
print("network weights:", f"{count_parameters(net):,}")
assert count_parameters(net) == 1_975_556
x = encode(G.new_games(ENVS, np.random.default_rng(0)), DEVICES["original"])
with torch.no_grad():
    for _ in range(3):
        net(x)
    if x.is_cuda: torch.cuda.synchronize()
    t = time.time()
    for _ in range(50):
        out = net(x)
    if x.is_cuda: torch.cuda.synchronize()
print(f"one forward pass for {ENVS} boards: {(time.time() - t) / 50 * 1000:.2f} ms -> output shape {tuple(out.shape)}")
del net, x, out

baseline = report.random_baseline(EVAL_GAMES)
json.dump(baseline, open("runs/random_baseline.json", "w"), indent=2)
print(f"random player over {baseline['games']} games: mean score {baseline['mean_score']:.0f}, "
      f"best tile {baseline['best_tile']}, mean moves {baseline['mean_moves']:.0f}")
""")

md("""
## Helpers to launch and watch the two runs
Each run is a separate `python train.py ...` process with its own GPU, writing to `runs/<mode>/`:
`log.csv` (one row per game), `losses.csv`, `progress.json`, `checkpoint.pt` (every 20 minutes),
`model.pt` / `model.npz` (final weights), `eval.json` and `stdout.txt`.
""")
code("""
def launch(mode, out, hours, extra=()):
    Path(out).mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "train.py", "--mode", mode, "--device", DEVICES[mode], "--out", str(out),
           "--hours", str(hours), "--episodes", str(EPISODES), "--envs", str(ENVS), *map(str, extra)]
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    log = open(Path(out) / "stdout.txt", "a")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)


def show_progress(outs):
    for m, d in outs.items():
        p = Path(d) / "progress.json"
        if p.exists():
            q = json.load(open(p))
            print(f"  {m:9s} {q['hours']:5.2f} h | games {q['episodes']:>8,} | moves {q['transitions']:>12,} "
                  f"({q['moves_per_sec']:,.0f}/s) | avg score (last 100) {q['avg_score_last_100']:7.0f} | "
                  f"best tile {q['best_tile']:5d} | eps {q['epsilon']:.4f} | loss {q['last_loss']:.4f}")
        else:
            print(f"  {m:9s} starting...")


def wait_all(procs, outs, every=600):
    last = 0
    while True:
        alive = [m for m, p in procs.items() if p.poll() is None]
        if time.time() - last > every or not alive:
            print(time.strftime("%H:%M:%S"), "| running:", ", ".join(alive) or "none")
            show_progress(outs)
            last = time.time()
        if not alive:
            break
        time.sleep(15)
    for m, p in procs.items():
        if p.returncode != 0:
            print(Path(outs[m], "stdout.txt").read_text()[-4000:])
            raise RuntimeError(f"the {m} run failed (exit code {p.returncode}); its log is printed above")
""")

md("""
## Smoke test (about 4 minutes)
Both runs train for 90 seconds, save a checkpoint, then **resume from it** for another 30 seconds and run a
short evaluation. If this cell finishes without an error, the long run will work.
""")
code("""
if SMOKE_TEST:
    shutil.rmtree("smoke", ignore_errors=True)
    outs = {m: f"smoke/{m}" for m in DEVICES}
    common = ["--eval_games", 20, "--learn_start", 5000, "--ckpt_minutes", 0.5]
    procs = {m: launch(m, outs[m], 90 / 3600, common) for m in DEVICES}
    wait_all(procs, outs, every=30)
    procs = {m: launch(m, outs[m], 120 / 3600, common + ["--resume", outs[m]]) for m in DEVICES}
    wait_all(procs, outs, every=30)
    for m in DEVICES:
        assert Path(outs[m], "DONE").exists() and Path(outs[m], "model.pt").exists(), m
        print(f"--- {m} ---")
        print("".join(Path(outs[m], "stdout.txt").read_text().splitlines(True)[-6:]))
    print("Smoke test passed.")
""")

md("""
## Full training
Both runs start together and this cell waits for them, printing progress every 15 minutes. With the defaults
each run stops after 200,001 games or 10 hours, whichever comes first, then evaluates its final network on
1000 fresh games with no exploration.

In an interactive session you can interrupt this cell and the runs keep going in the background. Running the
cell again re-attaches to them instead of starting new ones.
""")
code("""
outs = {m: f"runs/{m}" for m in DEVICES}
try:
    PROCS
except NameError:
    PROCS = {}
for m in DEVICES:
    if m in PROCS and PROCS[m].poll() is None:
        print(m, "is still running - re-attaching")
        continue
    if Path(outs[m], "DONE").exists():
        print(m, "already finished - skipping (delete runs/%s to train again)" % m)
        continue
    extra = ["--eval_games", EVAL_GAMES]
    if RESUME_FROM.get(m):
        extra += ["--resume", RESUME_FROM[m]]
    PROCS[m] = launch(m, outs[m], RUN_HOURS, extra)
    print("started", m, "on", DEVICES[m])
wait_all({m: p for m, p in PROCS.items()}, outs, every=900)
for m in DEVICES:
    print(f"--- {m} ---")
    print("".join(Path(outs[m], "stdout.txt").read_text().splitlines(True)[-4:]))
""")

md("## Results")
code("""
import json
from pathlib import Path
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
import report

runs = {m: f"runs/{m}" for m in DEVICES}
report.plot_training(runs, "training_curves.png"); plt.show()

baseline = json.load(open("runs/random_baseline.json"))
table, rows = report.results_table(runs, baseline)
display(table)
report.plot_reach(rows, "evaluation_tiles.png"); plt.show()

summary = ["# 2048 DQN results", "",
           f"Greedy evaluation of each final network on {EVAL_GAMES} new games (no exploration).", "",
           report.table_markdown(table), ""]
for m in DEVICES:
    p = Path(runs[m], "progress.json")
    if p.exists():
        q = json.load(open(p))
        summary.append(f"* **{m}**: trained for {q['episodes']:,} games / {q['transitions']:,} moves in "
                       f"{q['hours']:.1f} h; best training tile {q['best_tile']}, best training score {q['best_score']:,}")
Path("results.md").write_text("\\n".join(summary) + "\\n")
table.to_csv("results.csv")
display(Markdown("\\n".join(summary)))
""")

md("### Watch the trained bots play")
code("""
from pathlib import Path
from IPython.display import display, Image as ShowImage
import report
from agents import make_agent
from train import get_args

runs = {m: f"runs/{m}" for m in DEVICES}

for m in DEVICES:
    ck = Path(runs[m], "checkpoint.pt")
    if not ck.exists():
        continue
    agent = make_agent(m, DEVICES[m], get_args([]))
    agent.load(ck)
    sc, tile, moves = report.record_game(agent, f"game_{m}.gif")
    print(f"{m}: one greedy game -> score {sc:,}, biggest tile {tile}, {moves} moves  (saved game_{m}.gif)")
    display(ShowImage(filename=f"game_{m}_final.png"))
""")

md("### Package everything for download")
code("""
import shutil
from pathlib import Path
shutil.rmtree("smoke", ignore_errors=True)
pack = Path("package"); shutil.rmtree(pack, ignore_errors=True); pack.mkdir()
shutil.copytree("runs", pack / "runs", ignore=shutil.ignore_patterns("checkpoint.tmp"))
for f in ["training_curves.png", "evaluation_tiles.png", "results.md", "results.csv",
          "game2048.py", "agents.py", "train.py", "report.py"] + [str(p) for p in Path(".").glob("game_*")]:
    if Path(f).exists():
        shutil.copy(f, pack / Path(f).name)
shutil.make_archive("2048_results", "zip", root_dir=pack)
shutil.rmtree(pack)
for p in sorted(Path(".").glob("*")):
    if p.is_file():
        print(f"{p.name:28s} {p.stat().st_size / 1e6:8.2f} MB")
print("\\nDownload 2048_results.zip from the Output tab of this notebook version.")
""")

md("""
## What differs between the two runs
| | original | improved |
|---|---|---|
| Network, input encoding, reward | same | same |
| Experience | 6000-sample memory, used once, then emptied | 500,000-move replay buffer, sampled every step |
| Target | r + 0.9 · max Q(next) from the same network, computed when the move is played | r + 0.9 · Q_target(next, best legal move by the online net) (Double DQN), computed at training time |
| Game over | still adds 0.9 · max Q(next) | target = r |
| Illegal moves | labelled 0 when ranked above the played move | never chosen, never used in targets |
| Loss / optimiser | squared error, RMSProp, lr 0.0005 × 0.9^(updates/1000) | Huber, Adam, lr 0.0001 |
| Exploration | ε ÷ 1.005 every 2500 moves to 0.1; after 10,000 games every move, no floor | ε linear 0.9 → 0.01 over 10M moves |

Both runs play 256 games in parallel, so their learning is not move-for-move identical to the single-game
notebook, but every per-move rule above is the same as described.

## Resuming after the 12-hour limit
1. Open the finished version → **Output** → **Create a new dataset** from it (or, in a new notebook version,
   **Add Input → Your Work** and pick this notebook's output).
2. Set `RESUME_FROM`, for example `{"original": "/kaggle/input/<name>/runs/original", "improved": "/kaggle/input/<name>/runs/improved"}`.
   The exact path is shown in the Input panel on the right.
3. Raise `EPISODES` if the earlier run already reached it, then Save & Run All again.
   Training continues from the last checkpoint and the logs carry on where they stopped.
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"},
                   "accelerator": "GPU",
                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": False,
                              "language": "python", "sourceType": "notebook"}},
      "nbformat": 4, "nbformat_minor": 4}
out = Path("/mnt/user-data/outputs/2048_dqn_kaggle.ipynb")
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(nb, open(out, "w"), indent=1, ensure_ascii=False)
print("cells:", len(cells), "->", out)

"""Plots, result tables and a GIF of the trained bot. Used by the notebook after training."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

import game2048 as G
import train

COLORS = {"original": "#2b5fa8", "improved": "#d0743c", "random": "#888780"}


class RandomAgent:
    """Plays a uniformly random legal move (evaluate() masks illegal ones)."""
    def __init__(self, seed=0):
        self.rng, self.updates = np.random.default_rng(seed), 0

    def q_values(self, exps):
        return self.rng.random((len(exps), 4)).astype(np.float32)

    def lr(self):
        return 0.0


def random_baseline(n_games=1000, seed=0):
    return train.evaluate(RandomAgent(seed), n_games, np.random.default_rng(seed))


def load_log(run_dir):
    p = Path(run_dir) / "log.csv"
    return pd.read_csv(p) if p.exists() else None


def plot_training(runs, save_path=None, block=50):
    """runs: {name: run_dir}. Average score per `block` games (like the original README graph),
    share of games reaching 2048 per 1000 games, and the training loss."""
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
    for name, d in runs.items():
        log = load_log(d)
        if log is None or len(log) == 0:
            continue
        c = COLORS.get(name)
        n = len(log) // block * block
        if n:
            avg = log["score"].values[:n].reshape(-1, block).mean(1)
            axs[0].plot(np.arange(len(avg)) * block, avg, color=c, lw=1, label=name)
        m = len(log) // 1000 * 1000
        if m:
            r2048 = (log["max_tile"].values[:m] >= 2048).reshape(-1, 1000).mean(1) * 100
            axs[1].plot(np.arange(len(r2048)) * 1000, r2048, color=c, lw=1.5, label=name)
        lp = Path(d) / "losses.csv"
        if lp.exists():
            loss = pd.read_csv(lp)
            if len(loss):
                axs[2].plot(loss["update"], loss["loss"].rolling(20, min_periods=1).mean(), color=c, lw=1, label=name)
    axs[0].set(title=f"Average score per {block} games", xlabel="games played", ylabel="score")
    axs[1].set(title="Games reaching 2048 (% per 1000 games)", xlabel="games played", ylabel="%")
    axs[2].set(title="Training loss (smoothed)", xlabel="gradient updates", ylabel="loss", yscale="log")
    for ax in axs:
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130)
    return fig


def results_table(runs, baseline=None):
    rows = {}
    for name, d in runs.items():
        p = Path(d) / "eval.json"
        if p.exists():
            rows[name] = json.load(open(p))
    if baseline is not None:
        rows["random"] = baseline
    table = pd.DataFrame({
        name: {"games": e["games"], "mean score": round(e["mean_score"]), "median score": round(e["median_score"]),
               "max score": e["max_score"], "mean moves": round(e["mean_moves"]), "best tile": e["best_tile"],
               **{f"reach {t}": f"{100 * e['reach_rate'][t]:.1f}%" for t in ["512", "1024", "2048", "4096"]}}
        for name, e in rows.items()}).T
    return table, rows


def plot_reach(rows, save_path=None):
    tiles = ["256", "512", "1024", "2048", "4096", "8192"]
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.8 / max(len(rows), 1)
    for k, (name, e) in enumerate(rows.items()):
        vals = [100 * e["reach_rate"][t] for t in tiles]
        ax.bar(np.arange(len(tiles)) + k * w, vals, w, label=name, color=COLORS.get(name))
    ax.set_xticks(np.arange(len(tiles)) + w * (len(rows) - 1) / 2, tiles)
    ax.set(title="Share of greedy evaluation games reaching each tile", xlabel="tile", ylabel="% of games")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130)
    return fig


TILE_BG = {0: "#cdc1b4", 1: "#eee4da", 2: "#ede0c8", 3: "#f2b179", 4: "#f59563", 5: "#f67c5f", 6: "#f65e3b",
           7: "#edcf72", 8: "#edcc61", 9: "#edc850", 10: "#edc53f", 11: "#edc22e"}


def _font(size):
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold")), size)
    except Exception:
        return ImageFont.load_default()


def draw_board(exps, score=0, move=0, cell=90, pad=10):
    size = 4 * cell + 5 * pad
    img = Image.new("RGB", (size, size + 50), "#faf8ef")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 50, size, size + 50], fill="#bbada0")
    d.text((pad, 12), f"score {score}   move {move}", fill="#776e65", font=_font(22))
    for i in range(4):
        for j in range(4):
            e = int(exps[i][j])
            x0, y0 = pad + j * (cell + pad), 50 + pad + i * (cell + pad)
            d.rounded_rectangle([x0, y0, x0 + cell, y0 + cell], 6, fill=TILE_BG.get(e, "#3c3a32"))
            if e:
                txt = str(2 ** e)
                f = _font(36 if len(txt) <= 2 else 30 if len(txt) == 3 else 24 if len(txt) == 4 else 19)
                tw, th = d.textbbox((0, 0), txt, font=f)[2:]
                d.text((x0 + (cell - tw) / 2, y0 + (cell - th) / 2 - 4), txt,
                       fill="#776e65" if e <= 2 else "#f9f6f2", font=f)
    return img


def record_game(agent, gif_path, seed=7, frame_every=1, max_frames=900, ms_per_frame=60):
    """Play one greedy game and save it as a GIF. Returns (score, best tile, moves)."""
    rng = np.random.default_rng(seed)
    b = G.new_games(1, rng)
    score, move, frames = 0, 0, []
    while True:
        if move % frame_every == 0:
            frames.append(draw_board(b[0], score, move))
        nxt, sc, _, legal = G.all_moves(b)
        if not legal[:, 0].any():
            break
        q = np.where(legal[:, 0], agent.q_values(b)[0], -np.inf)
        a = int(q.argmax())
        b = nxt[a].copy()
        G.spawn(b, rng)
        score += int(sc[a, 0])
        move += 1
    frames.append(draw_board(b[0], score, move))
    if len(frames) > max_frames:                       # keep the file small: thin out the middle
        keep = np.unique(np.linspace(0, len(frames) - 1, max_frames).astype(int))
        frames = [frames[k] for k in keep]
    frames += [frames[-1]] * 25                        # pause on the final board
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=ms_per_frame, loop=0)
    frames[-1].save(str(gif_path).replace(".gif", "_final.png"))
    return score, int(2 ** int(b.max())), move


def table_markdown(df):
    """DataFrame -> GitHub markdown table (no extra packages needed)."""
    cols = ["run"] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row.values]) + " |")
    return "\n".join(lines)

"""
Train a 2048 agent. Run:  python train.py --mode original --device cuda:0 --out runs/original

Many games are played in parallel (--envs, default 256) so the GPU evaluates
256 boards in one forward pass instead of one board at a time.

mode = original : the notebook's algorithm, step for step
  * epsilon-greedy: random LEGAL move with prob. epsilon, else the highest-Q legal move
  * reward = merges + 0.1*log2(max tile) if the max tile changed
  * label = network's own Q-values, with the played move set to r + 0.9 * max Q(next board)
    (illegal moves ranked above the played one get label 0)
  * memory of 6000 samples -> shuffle -> 11 RMSProp steps of 512 -> memory emptied
  * epsilon / 1.005 every 2500 moves while > 0.1; after 10,000 games every move (no floor)

mode = improved : same network, same reward, fixed learning algorithm
  * rolling replay buffer (500k), sampled every step; target network; Double DQN;
    Huber loss; Adam; illegal moves masked; target = r when the game ends;
    epsilon decays linearly to a floor of 0.01
"""
import argparse
import csv
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

import game2048 as G


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["original", "improved"], default="original")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default="runs/original")
    p.add_argument("--episodes", type=int, default=200001, help="stop after this many finished games")
    p.add_argument("--hours", type=float, default=10.5, help="stop after this much training time")
    p.add_argument("--envs", type=int, default=256, help="games played in parallel")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gamma", type=float, default=0.9)
    # original mode
    p.add_argument("--mem_capacity", type=int, default=6000)
    p.add_argument("--batch_size", type=int, default=512)
    # improved mode
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--buffer", type=int, default=500_000)
    p.add_argument("--learn_start", type=int, default=20_000)
    p.add_argument("--updates_per_step", type=int, default=2)
    p.add_argument("--target_sync", type=int, default=2000)
    p.add_argument("--eps_start", type=float, default=0.9)
    p.add_argument("--eps_end", type=float, default=0.01)
    p.add_argument("--eps_decay_moves", type=int, default=10_000_000)
    # housekeeping
    p.add_argument("--ckpt_minutes", type=float, default=20)
    p.add_argument("--eval_games", type=int, default=500)
    p.add_argument("--resume", default="", help="folder with checkpoint.pt (+ log.csv) from an earlier run")
    return p.parse_args(argv)


class ReplayBuffer:
    def __init__(self, cap):
        self.cap, self.n, self.i = cap, 0, 0
        self.s = np.zeros((cap, 4, 4), np.uint8)
        self.s2 = np.zeros((cap, 4, 4), np.uint8)
        self.a = np.zeros(cap, np.uint8)
        self.r = np.zeros(cap, np.float32)
        self.done = np.zeros(cap, bool)
        self.legal2 = np.zeros((cap, 4), bool)

    def add(self, s, a, r, s2, done, legal2):
        k = len(s)
        idx = (self.i + np.arange(k)) % self.cap
        self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.done[idx], self.legal2[idx] = s, a, r, s2, done, legal2
        self.i = (self.i + k) % self.cap
        self.n = min(self.n + k, self.cap)

    def sample(self, b, rng):
        idx = rng.integers(0, self.n, b)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.done[idx], self.legal2[idx]


def reward(prev, after, merges):
    """merges + 0.1*log2(new max tile) if the max tile changed (exponent = log2 of the tile)."""
    pmax = prev.reshape(len(prev), -1).max(1)
    nmax = after.reshape(len(after), -1).max(1)
    return merges + np.where(nmax != pmax, 0.1 * nmax, 0.0)


class CsvLog:
    def __init__(self, path, header):
        self.path, self.header, self.rows = Path(path), header, []

    def add(self, row):
        self.rows.append(row)

    def flush(self):
        if not self.rows:
            return
        new = not self.path.exists()
        with open(self.path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(self.header)
            w.writerows(self.rows)
        self.rows = []


def evaluate(agent, n_games, rng, n_parallel=256):
    """Greedy play (epsilon = 0, illegal moves masked). Returns summary statistics."""
    scores, tiles, moves = [], [], []
    started = min(n_parallel, n_games)
    boards = G.new_games(started, rng)
    sc = np.zeros(started, np.int64)
    mv = np.zeros(started, np.int64)
    live = np.ones(started, bool)
    while live.any():
        idx = np.flatnonzero(live)
        b = boards[idx]
        nxt, score, _, legal = G.all_moves(b)
        q = np.where(legal.T, agent.q_values(b), -np.inf)
        a = q.argmax(1)
        ar = np.arange(len(idx))
        after = nxt[a, ar]
        G.spawn(after, rng)
        sc[idx] += score[a, ar]
        mv[idx] += 1
        boards[idx] = after
        dead = idx[~G.legal_moves(after).any(1)]
        for i in dead:
            scores.append(int(sc[i]))
            tiles.append(int(2 ** int(boards[i].max())))
            moves.append(int(mv[i]))
            if started < n_games:                        # start another game in this slot
                boards[i] = G.new_games(1, rng)[0]
                sc[i] = mv[i] = 0
                started += 1
            else:
                live[i] = False
    scores, tiles = np.array(scores), np.array(tiles)
    reach = {str(t): float((tiles >= t).mean()) for t in [256, 512, 1024, 2048, 4096, 8192]}
    return {"games": len(scores), "mean_score": float(scores.mean()), "median_score": float(np.median(scores)),
            "max_score": int(scores.max()), "mean_moves": float(np.mean(moves)),
            "best_tile": int(tiles.max()), "reach_rate": reach,
            "tile_counts": {str(t): int(c) for t, c in zip(*np.unique(tiles, return_counts=True))}}


def select_original(q, legal_t, explore, a_rand):
    """The notebook's move choice and starting labels, for N boards at once.
    Greedy: walk the moves from highest to lowest Q, give each illegal one label 0,
    play the first legal one (if none is legal, every label becomes 0)."""
    n = len(q)
    has_legal = legal_t.any(1)
    order = np.argsort(-q, axis=1, kind="stable")             # best Q first
    first = np.take_along_axis(legal_t, order, 1).argmax(1)   # position of the first legal move
    a_greedy = order[np.arange(n), first]
    a = np.where(explore, a_rand, a_greedy)
    labels = q.copy()
    ranked_above = np.arange(4)[None, :] < first[:, None]
    ranked_above[~has_legal] = True
    zero = np.zeros((n, 4), bool)
    np.put_along_axis(zero, order, ranked_above, 1)
    labels[zero & ~explore[:, None]] = 0.0
    return a, labels


def run(args, agent=None):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    if agent is None:
        import torch
        from agents import make_agent, count_parameters
        torch.manual_seed(args.seed)
        agent = make_agent(args.mode, args.device, args)
        gpu = torch.cuda.get_device_name(agent.device) if agent.device.type == "cuda" else "CPU"
        print(f"[{args.mode}] device={args.device} ({gpu})  parameters={count_parameters(agent.net):,}", flush=True)

    st = {"episodes": 0, "transitions": 0, "epsilon": args.eps_start if args.mode == "improved" else 0.9,
          "total_iters": 1, "rounds": 0, "best_score": 0, "best_tile": 0, "elapsed": 0.0}
    if args.resume:
        rdir = Path(args.resume)
        for name in ["log.csv", "losses.csv"]:
            if (rdir / name).exists() and not (out / name).exists() and rdir.resolve() != out.resolve():
                shutil.copy(rdir / name, out / name)
        st.update(agent.load(rdir / "checkpoint.pt"))
        print(f"[{args.mode}] resumed: {st['episodes']} games, {st['transitions']:,} moves, "
              f"{st['elapsed'] / 3600:.2f} h already done", flush=True)
    json.dump(vars(args), open(out / "config.json", "w"), indent=2)

    eplog = CsvLog(out / "log.csv", ["episode", "score", "max_tile", "moves", "epsilon", "transitions", "hours"])
    losslog = CsvLog(out / "losses.csv", ["update", "loss", "lr", "transitions", "hours"])
    N = args.envs
    boards = G.new_games(N, rng)
    ep_score = np.zeros(N, np.int64)
    ep_moves = np.zeros(N, np.int64)
    recent = []                                # last 100 scores, for progress printing
    mem_s, mem_y = [], []                      # original mode memory
    buf = ReplayBuffer(args.buffer) if args.mode == "improved" else None
    t0, last_flush, last_ckpt, last_print = time.time(), time.time(), time.time(), time.time()
    elapsed0 = st["elapsed"]
    last_loss = float("nan")

    def hours():
        return (elapsed0 + time.time() - t0) / 3600

    def save_checkpoint():
        st["elapsed"] = elapsed0 + time.time() - t0
        tmp = out / "checkpoint.tmp"
        agent.save(tmp, dict(st))
        os.replace(tmp, out / "checkpoint.pt")

    def progress():
        p = {"mode": args.mode, "episodes": st["episodes"], "transitions": st["transitions"],
             "epsilon": st["epsilon"], "avg_score_last_100": float(np.mean(recent)) if recent else 0.0,
             "best_score": st["best_score"], "best_tile": st["best_tile"], "updates": agent.updates,
             "lr": agent.lr(), "last_loss": last_loss, "hours": hours(),
             "moves_per_sec": (st["transitions"] - tr0) / max(time.time() - t0, 1e-9)}
        json.dump(p, open(out / "progress.json", "w"), indent=2)
        return p

    tr0 = st["transitions"]
    while st["episodes"] < args.episodes and hours() < args.hours:
        ar = np.arange(N)
        nxt, score, merges, legal = G.all_moves(boards)        # (4,N,...)
        legal_t = legal.T                                       # (N,4)
        has_legal = legal_t.any(1)
        q = agent.q_values(boards)
        explore = rng.random(N) < st["epsilon"]
        keys = rng.random((N, 4))
        keys[~legal_t] = -1.0
        a_rand = keys.argmax(1)                                 # uniform random legal move

        if args.mode == "original":
            a, labels = select_original(q, legal_t, explore, a_rand)

            moved = has_legal
            stored = moved | (~explore & ~has_legal)             # notebook stores the all-zero sample too
            mi = np.flatnonzero(moved)
            after = nxt[a[mi], mi]
            G.spawn(after, rng)
            r = reward(boards[mi], after, merges[a[mi], mi])
            qn = agent.q_values(after).max(1)
            labels[mi, a[mi]] = r + args.gamma * qn
            ep_score[mi] += score[a[mi], mi]
            ep_moves[mi] += 1
            mem_s.append(boards[stored].copy())
            mem_y.append(labels[stored].astype(np.float32))
            boards[mi] = after
            ended = np.flatnonzero(~has_legal)

            k = int(stored.sum())                                # epsilon schedule, exactly as the notebook
            t1 = st["total_iters"]
            if st["episodes"] > 10000:
                st["epsilon"] /= 1.005 ** k
            else:
                for v in range(((t1 + 2499) // 2500) * 2500, t1 + k, 2500):
                    if v > 0 and st["epsilon"] > 0.1:
                        st["epsilon"] /= 1.005
            st["total_iters"] += k
            st["transitions"] += len(mi)

            if sum(len(x) for x in mem_s) >= args.mem_capacity:  # train, then empty the memory
                S, Y = np.concatenate(mem_s), np.concatenate(mem_y)
                perm = rng.permutation(len(S))
                S, Y = S[perm], Y[perm]
                cap = args.mem_capacity
                mem_s, mem_y = [S[cap:]], [Y[cap:]]
                losses = [agent.train_batch(S[i:i + args.batch_size], Y[i:i + args.batch_size])
                          for i in range(0, cap - args.batch_size + 1, args.batch_size)]
                last_loss = float(np.mean(losses))
                st["rounds"] += 1
                losslog.add([agent.updates, last_loss, agent.lr(), st["transitions"], round(hours(), 4)])
        else:
            qm = np.where(legal_t, q, -np.inf)
            a = np.where(explore, a_rand, qm.argmax(1))
            after = nxt[a, ar]
            G.spawn(after, rng)
            r = reward(boards, after, merges[a, ar])
            legal2 = G.legal_moves(after)
            done = ~legal2.any(1)
            buf.add(boards, a, r, after, done, legal2)
            ep_score += score[a, ar]
            ep_moves += 1
            boards = after
            ended = np.flatnonzero(done)
            st["transitions"] += N
            frac = min(1.0, st["transitions"] / args.eps_decay_moves)
            st["epsilon"] = args.eps_start + frac * (args.eps_end - args.eps_start)
            if buf.n >= args.learn_start:
                for _ in range(args.updates_per_step):
                    last_loss = agent.train_batch(*buf.sample(args.batch_size, rng))
                if agent.updates % 500 < args.updates_per_step:
                    losslog.add([agent.updates, last_loss, agent.lr(), st["transitions"], round(hours(), 4)])

        for i in ended:                                          # log finished games, start new ones
            sc, tile = int(ep_score[i]), int(2 ** int(boards[i].max()))
            eplog.add([st["episodes"], sc, tile, int(ep_moves[i]), round(st["epsilon"], 5), st["transitions"],
                       round(hours(), 4)])
            recent.append(sc)
            st["episodes"] += 1
            st["best_score"] = max(st["best_score"], sc)
            st["best_tile"] = max(st["best_tile"], tile)
        if len(ended):
            recent = recent[-100:]
            boards[ended] = G.new_games(len(ended), rng)
            ep_score[ended] = 0
            ep_moves[ended] = 0

        now = time.time()
        if now - last_flush > 30:
            eplog.flush(); losslog.flush(); progress(); last_flush = now
        if now - last_print > 300:
            p = progress()
            print(f"[{args.mode}] {p['hours']:.2f} h | games {p['episodes']:,} | moves {p['transitions']:,} "
                  f"({p['moves_per_sec']:.0f}/s) | avg score(100) {p['avg_score_last_100']:.0f} | "
                  f"best tile {p['best_tile']} | eps {p['epsilon']:.4f} | loss {last_loss:.4f}", flush=True)
            last_print = now
        if now - last_ckpt > args.ckpt_minutes * 60:
            save_checkpoint(); last_ckpt = now

    eplog.flush(); losslog.flush()
    save_checkpoint()
    agent.save_weights(out / "model.pt")
    p = progress()
    print(f"[{args.mode}] training finished: {p['episodes']:,} games, {p['transitions']:,} moves, "
          f"{p['hours']:.2f} h, best tile {p['best_tile']}", flush=True)
    if args.eval_games > 0:
        ev = evaluate(agent, args.eval_games, np.random.default_rng(12345))
        json.dump(ev, open(out / "eval.json", "w"), indent=2)
        print(f"[{args.mode}] evaluation over {ev['games']} greedy games: mean score {ev['mean_score']:.0f}, "
              f"best tile {ev['best_tile']}, reach rates {ev['reach_rate']}", flush=True)
    (out / "DONE").write_text("ok")
    return st


if __name__ == "__main__":
    run(get_args())

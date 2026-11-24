"""
The Q-network and the two learning agents.

QNet           : the same architecture as Train-2048.ipynb, written in PyTorch.
OriginalAgent  : learns exactly like the original notebook (label-vector loss,
                 TF1-style RMSProp, learning rate 0.0005 x 0.9^(updates // 1000)).
ImprovedAgent  : textbook DQN fixes - target network, Double DQN, Huber loss,
                 Adam, illegal moves masked, correct terminal states.
                 (The replay buffer lives in train.py.)

TensorFlow 1 -> PyTorch cheat sheet
  tf.nn.conv2d(x, W[1,2,16,128], 'VALID')  ->  nn.Conv2d(16, 128, kernel_size=(1, 2))
  input layout NHWC (batch,4,4,16)         ->  NCHW (batch,16,4,4)
  tf.matmul(h, W) + b                      ->  nn.Linear
  tf.Session / placeholders                ->  just call the network like a function
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def encode(exps, device):
    """(N,4,4) uint8 tile exponents -> (N,16,4,4) one-hot float tensor on `device`."""
    t = torch.from_numpy(np.ascontiguousarray(exps)).to(device, non_blocking=True).long().clamp_(0, 15)
    return F.one_hot(t, 16).permute(0, 3, 1, 2).float()


class QNet(nn.Module):
    def __init__(self, depth1=128, depth2=128, hidden=256):
        super().__init__()
        # layer 1 (the notebook's conv1_layer1 and conv2_layer1) - no biases, as in the original
        self.conv_a = nn.Conv2d(16, depth1, kernel_size=(1, 2), bias=False)     # horizontal pairs -> A
        self.conv_b = nn.Conv2d(16, depth1, kernel_size=(2, 1), bias=False)     # vertical pairs   -> B
        # layer 2 (conv1_layer2 and conv2_layer2) - each one is SHARED by branch A and branch B
        self.conv_h = nn.Conv2d(depth1, depth2, kernel_size=(1, 2), bias=False)
        self.conv_v = nn.Conv2d(depth1, depth2, kernel_size=(2, 1), bias=False)
        expand = 2 * 4 * depth2 * 2 + 3 * 3 * depth2 * 2 + 4 * 3 * depth1 * 2     # = 7,424
        self.fc1 = nn.Linear(expand, hidden)
        self.fc2 = nn.Linear(hidden, 4)
        for p in self.parameters():   # tf.truncated_normal(stddev=0.01), weights and biases
            nn.init.trunc_normal_(p, mean=0.0, std=0.01, a=-0.02, b=0.02)

    def forward(self, x):
        a = F.relu(self.conv_a(x))      # (N,128,4,3)
        b = F.relu(self.conv_b(x))      # (N,128,3,4)
        a1 = F.relu(self.conv_h(a))     # (N,128,4,2)  sees 1x3
        a2 = F.relu(self.conv_v(a))     # (N,128,3,3)  sees 2x2
        b1 = F.relu(self.conv_h(b))     # (N,128,3,3)  sees 2x2
        b2 = F.relu(self.conv_v(b))     # (N,128,2,4)  sees 3x1
        h = torch.cat([t.flatten(1) for t in (a, b, a1, a2, b1, b2)], dim=1)   # (N,7424)
        return self.fc2(F.relu(self.fc1(h)))                                     # (N,4) Q-values


class BaseAgent:
    def __init__(self, device):
        self.device = torch.device(device)
        self.net = QNet().to(self.device)
        self.updates = 0

    @torch.no_grad()
    def q_values(self, exps):
        if len(exps) == 0:
            return np.zeros((0, 4), np.float32)
        self.net.eval()
        return self.net(encode(exps, self.device)).float().cpu().numpy()

    def lr(self):
        raise NotImplementedError

    def save(self, path, extra):
        torch.save({"agent": self.state_dict(), "extra": extra}, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.load_state_dict(ck["agent"])
        return ck["extra"]

    def save_weights(self, path):
        """Weights only (small file) plus a NumPy copy that needs no PyTorch to read."""
        torch.save(self.net.state_dict(), path)
        np.savez(str(path).replace(".pt", ".npz"),
                 **{k: v.detach().cpu().numpy() for k, v in self.net.state_dict().items()})


class OriginalAgent(BaseAgent):
    """Faithful copy of the notebook's learning rule."""

    def __init__(self, device, lr=5e-4, decay_every=1000, decay_rate=0.9, rho=0.9, eps=1e-10):
        super().__init__(device)
        self.lr0, self.decay_every, self.decay_rate, self.rho, self.eps = lr, decay_every, decay_rate, rho, eps
        # TF1's RMSPropOptimizer starts its running average of g^2 at 1.0 (PyTorch's starts at 0),
        # so RMSProp is written out by hand to match the original exactly.
        self.ms = [torch.ones_like(p) for p in self.net.parameters()]

    def lr(self):
        # tf.train.exponential_decay(0.0005, global_step, 1000, 0.90, staircase=True)
        return self.lr0 * self.decay_rate ** (self.updates // self.decay_every)

    def train_batch(self, states, labels):
        self.net.train()
        x = encode(states, self.device)
        y = torch.from_numpy(labels).to(self.device)
        q = self.net(x)
        loss = ((y - q) ** 2).sum(dim=1).mean() / 2.0        # same loss as the notebook
        self.net.zero_grad(set_to_none=True)
        loss.backward()
        lr = self.lr()
        with torch.no_grad():
            for p, ms in zip(self.net.parameters(), self.ms):
                g = p.grad
                ms.mul_(self.rho).addcmul_(g, g, value=1 - self.rho)    # ms = 0.9 ms + 0.1 g^2
                p.addcdiv_(g, (ms + self.eps).sqrt(), value=-lr)        # w -= lr g / sqrt(ms + eps)
        self.updates += 1
        return float(loss)

    def state_dict(self):
        return {"net": self.net.state_dict(), "ms": self.ms, "updates": self.updates}

    def load_state_dict(self, d):
        self.net.load_state_dict(d["net"])
        self.ms = [m.to(self.device) for m in d["ms"]]
        self.updates = d["updates"]


class ImprovedAgent(BaseAgent):
    """DQN with a target network, Double DQN, Huber loss, Adam and legal-move masking."""

    def __init__(self, device, lr=1e-4, gamma=0.9, target_sync=2000, grad_clip=10.0):
        super().__init__(device)
        self.target = QNet().to(self.device)
        self.target.load_state_dict(self.net.state_dict())
        self.target.eval()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.target_sync, self.grad_clip, self.lr0 = gamma, target_sync, grad_clip, lr

    def lr(self):
        return self.lr0

    def train_batch(self, s, a, r, s2, done, legal2):
        dev = self.device
        self.net.train()
        x, x2 = encode(s, dev), encode(s2, dev)
        a = torch.from_numpy(a.astype(np.int64)).to(dev)
        r = torch.from_numpy(r.astype(np.float32)).to(dev)
        done = torch.from_numpy(done.astype(np.float32)).to(dev)
        mask = torch.from_numpy(legal2).to(dev)
        q = self.net(x).gather(1, a[:, None]).squeeze(1)                    # Q(s, a) for the move played
        with torch.no_grad():
            best = self.net(x2).masked_fill(~mask, -1e9).argmax(1, keepdim=True)   # Double DQN: online net chooses...
            q2 = self.target(x2).gather(1, best).squeeze(1)                         # ...target net evaluates
            q2 = torch.where(mask.any(1), q2, torch.zeros_like(q2))
            y = r + self.gamma * (1.0 - done) * q2                                  # terminal -> just r
        loss = F.smooth_l1_loss(q, y)                                               # Huber loss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
        self.opt.step()
        self.updates += 1
        if self.updates % self.target_sync == 0:
            self.target.load_state_dict(self.net.state_dict())
        return float(loss)

    def state_dict(self):
        return {"net": self.net.state_dict(), "target": self.target.state_dict(),
                "opt": self.opt.state_dict(), "updates": self.updates}

    def load_state_dict(self, d):
        self.net.load_state_dict(d["net"])
        self.target.load_state_dict(d["target"])
        self.opt.load_state_dict(d["opt"])
        self.updates = d["updates"]


def make_agent(mode, device, args):
    if mode == "original":
        return OriginalAgent(device)
    return ImprovedAgent(device, lr=args.lr, gamma=args.gamma, target_sync=args.target_sync)


def count_parameters(net):
    return sum(p.numel() for p in net.parameters())

"""Small networks: trained with PyTorch, run with numpy so simulation workers stay light."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=16)
def load(path):
    """The saved network as a function from input to raw output."""
    f = np.load(path)
    layers = [(f[f"w{i}"], f[f"b{i}"]) for i in range(int(f["n"]))]
    mean, std = f["mean"], f["std"]

    def net(x):
        x = np.clip((x - mean) / std, -5, 5)
        for w, b in layers[:-1]:
            x = np.maximum(x @ w + b, 0)
        return x @ layers[-1][0] + layers[-1][1]

    return net


def train(x, y, out, steps, seed, new=None, init=None, binary=False, width=256, batch=256):
    """Fit y from x and save to `out`. With `new` = (x, y), half of every batch comes from it.
    With `init`, start from that saved network and keep its input scaling."""
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sizes = [x.shape[1], width, width, width, y.shape[1]]
    layers = [torch.nn.Linear(a, b) for a, b in zip(sizes, sizes[1:])]
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-2)
    if init:
        f = np.load(init)
        mean, std = f["mean"], f["std"]
        for i, l in enumerate(layers):
            l.weight.data, l.bias.data = torch.tensor(f[f"w{i}"]).T.contiguous(), torch.tensor(f[f"b{i}"])
    net = torch.nn.Sequential(*[m for l in layers for m in (l, torch.nn.ReLU())][:-1])
    scale = lambda a: torch.tensor(np.clip((a - mean) / std, -5, 5), dtype=torch.float32)
    sets = [(scale(a), torch.tensor(b, dtype=torch.float32)) for a, b in [(x, y)] + ([new] if new else [])]
    loss_fn = torch.nn.BCEWithLogitsLoss() if binary else torch.nn.MSELoss()
    opt = torch.optim.AdamW(net.parameters(), 3e-4 if init else 1e-3, weight_decay=1e-4)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        picks = [rng.integers(len(a), size=batch // len(sets)) for a, _ in sets]
        bx = torch.cat([a[p] for (a, _), p in zip(sets, picks)])
        by = torch.cat([b[p] for (_, b), p in zip(sets, picks)])
        loss = loss_fn(net(bx), by)
        opt.zero_grad()
        loss.backward()
        opt.step()
        decay.step()
    params = {}
    for i, l in enumerate(layers):
        params[f"w{i}"], params[f"b{i}"] = l.weight.detach().numpy().T, l.bias.detach().numpy()
    np.savez(out, n=len(layers), mean=mean.astype(np.float32), std=std.astype(np.float32), **params)
    return float(loss.detach())

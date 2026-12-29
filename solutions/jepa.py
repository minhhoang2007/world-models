"""Part 4. Latent dynamics without a decoder (JEPA), with and without regularization.
Run from the main folder: PYTHONPATH=. python solutions/jepa.py     (a few minutes)
"""
import torch
import env
from pixels import Z, Encoder, Latent, batch, make_data


def spread_loss(z):
    """Variance and covariance terms from VICReg. z: (n, Z)"""
    # TODO 1: centre z. Then add two terms:
    #   variance:   mean over dimensions of relu(1 - std)
    #   covariance: sum of squared OFF-diagonal covariances, divided by Z
    z = z - z.mean(0)
    std = (z.var(0) + 1e-4).sqrt()
    cov = z.T @ z / (len(z) - 1)
    off = cov - torch.diag(torch.diag(cov))
    return torch.relu(1 - std).mean() + (off**2).sum() / Z


def train(X, U, weight, steps=2000, H=5):
    torch.manual_seed(0)
    enc, dyn = Encoder(), Latent()
    opt = torch.optim.Adam([*enc.parameters(), *dyn.parameters()], 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x, u = batch(X, U, H, size=128)
        zs = enc(x.flatten(0, 1)).reshape(len(x), H + 1, Z)     # every frame pair encoded
        # TODO 2: start at zs[:, 0], roll forward with dyn, and compare each
        # prediction with zs[:, t+1]. `pred` is the mean over the H steps.
        z, pred = zs[:, 0], 0.0
        for t in range(H):
            z = dyn(z, u[:, t])
            pred = pred + ((z - zs[:, t + 1]) ** 2).mean() / H
        loss = pred + weight * spread_loss(zs[:, 0])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return enc, dyn, pred.item()


@torch.no_grad()
def probe(enc, train_set, test_set):
    """Linear probe: R^2 of cos, sin and velocity predicted from z, on new data."""
    def xy(d):
        X, _, S = d
        z = enc(X.flatten(0, 1))
        return torch.cat([z, torch.ones(len(z), 1)], 1), env.observe(S.reshape(-1, 2))
    A, y = xy(train_set)
    # TODO 3: fit W = argmin |A W - y|^2 with torch.linalg.lstsq (use
    # driver="gelsd"), then return R^2 for each of the 3 columns on test_set.
    W = torch.linalg.lstsq(A, y, driver="gelsd").solution
    A, y = xy(test_set)
    return 1 - ((A @ W - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


if __name__ == "__main__":
    data, test = make_data(300, 50, seed=1), make_data(100, 50, seed=2)
    r2 = {}
    for name, w in (("no regularization", 0.0), ("with regularization", 1.0)):
        enc, dyn, pred = train(*data[:2], weight=w)
        with torch.no_grad():
            std = enc(test[0].flatten(0, 1)).std(0).mean().item()
        r2[name] = probe(enc, data, test)
        c, s, v = r2[name].tolist()
        print(f"{name:19s} prediction loss {pred:.6f}   latent std {std:.4f}   "
              f"R2 cos {c:.3f}  sin {s:.3f}  speed {v:.3f}", flush=True)
    assert r2["with regularization"][:2].min() > 0.8, "the angle should be recoverable from z"
    print("OK")

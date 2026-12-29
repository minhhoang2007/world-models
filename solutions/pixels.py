"""Part 3. Latent dynamics from images: encoder, dynamics and decoder.
Run from the main folder: PYTHONPATH=. python solutions/pixels.py     (a few minutes; writes pixels_dream.png)
"""
import torch
import torch.nn as nn
import env

Z = 8  # size of the latent vector


class Encoder(nn.Module):
    """two 32x32 frames -> Z numbers"""
    def __init__(self):
        super().__init__()
        # TODO 1: three Conv2d layers with stride 2 (32 -> 16 -> 8 -> 4),
        # channels 2 -> 16 -> 32 -> 64, kernel 4, padding 1, SiLU between,
        # then Flatten, Linear to 128, SiLU, Linear to Z.
        self.net = nn.Sequential(
            nn.Conv2d(2, 16, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(64 * 16, 128), nn.SiLU(), nn.Linear(128, Z),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    """Z numbers -> two 32x32 frames"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(Z, 128), nn.SiLU(), nn.Linear(128, 64 * 16), nn.SiLU(), nn.Unflatten(1, (64, 4, 4)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(16, 2, 4, 2, 1),
        )

    def forward(self, z):
        return self.net(z)


class Latent(nn.Module):
    """z, action -> next z"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(Z + 1, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, Z))

    def forward(self, z, u):
        return z + self.net(torch.cat([z, u], 1))


def make_data(n, T, seed):
    """X[:, t] is the frame pair at time t, U[:, t] moves it to X[:, t+1]."""
    U = env.random_actions(n, T + 1, seed)
    S = env.rollout(env.reset(n, seed), U)
    return env.frames(S), U[:, 1:], S[:, 1:]


def batch(X, U, H, size=64):
    i = torch.randint(len(X), (size,))[:, None]
    t = torch.randint(U.shape[1] - H + 1, (size,))[:, None] + torch.arange(H + 1)
    return X[i, t], U[i, t[:, :-1]]


def train(X, U, steps=3000, H=5):
    torch.manual_seed(0)
    enc, dec, dyn = Encoder(), Decoder(), Latent()
    params = [*enc.parameters(), *dec.parameters(), *dyn.parameters()]
    opt = torch.optim.Adam(params, 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for k in range(steps):
        x, u = batch(X, U, H)
        # TODO 2: encode only x[:, 0], roll the latent forward H times with
        # dyn, decode every z (including the first) and compare with x[:, t].
        # `loss` is the average of these H+1 mean squared errors.
        z = enc(x[:, 0])
        loss = ((dec(z) - x[:, 0]) ** 2).mean()
        for t in range(H):
            z = dyn(z, u[:, t])
            loss = loss + ((dec(z) - x[:, t + 1]) ** 2).mean()
        loss = loss / (H + 1)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if k % 500 == 0:
            print(f"step {k:5d}  loss {loss.item():.5f}", flush=True)
    return enc, dec, dyn


@torch.no_grad()
def dream(enc, dec, dyn, x0, U):
    """Encode the first frame pair, then predict the rest."""
    z, out = enc(x0), []
    for t in range(U.shape[1]):
        z = dyn(z, U[:, t])
        out.append(dec(z)[:, 1])
    return torch.stack(out, 1)


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X, U, _ = make_data(300, 50, seed=1)
    enc, dec, dyn = train(X, U)
    Xt, Ut, _ = make_data(200, 40, seed=2)
    D = dream(enc, dec, dyn, Xt[:, 0], Ut)
    err = ((D - Xt[:, 1:, 1]) ** 2).mean((0, 2, 3))
    still = ((Xt[:, :1, 1] - Xt[:, 1:, 1]) ** 2).mean((0, 2, 3))
    for h in (1, 5, 10, 20, 40):
        print(f"H={h:2d}  prediction error {err[h-1]:.4f}   constant frame error {still[h-1]:.4f}")
    assert err[4] < still[4] / 3, "the prediction should be better than a constant frame"
    pick = [0, 4, 9, 14, 19, 24, 29, 34, 39]
    fig, ax = plt.subplots(2, len(pick), figsize=(len(pick) * 1.2, 2.8))
    for c, t in enumerate(pick):
        ax[0, c].imshow(Xt[0, t + 1, 1], cmap="magma", vmin=0, vmax=1); ax[0, c].set_title(f"t={t+1}", fontsize=9)
        ax[1, c].imshow(D[0, t], cmap="magma", vmin=0, vmax=1)
    for a in ax.flat: a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel("real"); ax[1, 0].set_ylabel("dream")
    plt.tight_layout(); plt.savefig("pixels_dream.png", dpi=150); print("OK, saved pixels_dream.png")

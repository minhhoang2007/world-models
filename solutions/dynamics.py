"""Part 1. Learn the dynamics f(obs, action) -> next obs and measure the error growth.
Run from the main folder: PYTHONPATH=. python solutions/dynamics.py     (about a minute; writes dynamics_error.png)
"""
import torch
import torch.nn as nn
import env


class Dynamics(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, obs, u):
        # TODO 1: predict the CHANGE in obs, and return obs + change.
        # Hint: the net takes obs and u concatenated (3 + 1 = 4 numbers).
        return obs + self.net(torch.cat([obs, u], 1))


def imagine(model, obs, U):
    """Open-loop rollout: the model is applied to its own predictions.
    obs: (n, 3), U: (n, H, 1) -> (n, H, 3)."""
    # TODO 2: apply the model H times, feeding each output back in.
    out = []
    for t in range(U.shape[1]):
        obs = model(obs, U[:, t])
        out.append(obs)
    return torch.stack(out, 1)


def make_data(n, T, seed):
    U = env.random_actions(n, T, seed)
    S = env.rollout(env.reset(n, seed), U)
    O = env.observe(S.reshape(-1, 2)).reshape(n, T + 1, 3)
    return O, U


def train(O, U, horizon=1, steps=3000, seed=0, model=None):
    """Loss = mean squared error over `horizon` imagined steps."""
    torch.manual_seed(seed)
    model = model or Dynamics()
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n, T = U.shape[:2]
    ar = torch.arange(horizon)
    for _ in range(steps):
        i = torch.randint(n, (256,))[:, None]
        t = torch.randint(T - horizon + 1, (256,))[:, None] + ar
        # TODO 3: imagine from O at the first time, compare with the true
        # O one step later. Store the mean squared error in `loss`.
        pred = imagine(model, O[i[:, 0], t[:, 0]], U[i, t])
        loss = ((pred - O[i, t + 1]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return model


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    O, U = make_data(200, 100, seed=1)
    Ot, Ut = make_data(500, 60, seed=2)          # never seen in training
    for h in (1, 10):
        m = train(O, U, horizon=h)
        with torch.no_grad():
            err = (imagine(m, Ot[:, 0], Ut) - Ot[:, 1:]).norm(dim=2)
        med, hi = err.median(0).values, err.quantile(0.9, dim=0)
        print(f"trained on {h:2d}-step loss | median error at H=1: {med[0]:.4f}  "
              f"H=10: {med[9]:.4f}  H=30: {med[29]:.4f}  H=60: {med[59]:.4f} | 90% at H=60: {hi[59]:.3f}")
        line, = plt.semilogy(range(1, 61), med, label=f"{h}-step loss, median")
        plt.semilogy(range(1, 61), hi, "--", color=line.get_color(), label=f"{h}-step loss, worst 10%")
        if h == 1:
            assert med[0] < 0.01, "one-step error is too big, check TODO 1 and 3"
    plt.xlabel("steps imagined ahead (H)"); plt.ylabel("error"); plt.legend(); plt.grid(alpha=.3)
    plt.savefig("dynamics_error.png", dpi=150); print("OK, saved dynamics_error.png")

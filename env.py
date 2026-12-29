"""Pendulum swing-up in plain PyTorch. Same physics as Gymnasium's Pendulum-v1,
but it steps thousands of pendulums at once and can draw them as small images.

angle th: 0 = upright, pi = hanging down.   action u: torque in [-2, 2].
"""
import math
import torch

G, DT, MAX_SPEED, MAX_TORQUE = 10.0, 0.05, 8.0, 2.0


def reset(n, seed=None):
    """n random states, shape (n, 2): angle and angular velocity."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    r = torch.rand(n, 2, generator=g) * 2 - 1
    return r * torch.tensor([math.pi, 1.0])


def step(s, u):
    """True physics. s: (n, 2), u: (n, 1) -> next state (n, 2)."""
    th, w = s[:, 0], s[:, 1]
    u = u[:, 0].clamp(-MAX_TORQUE, MAX_TORQUE)
    w = (w + (1.5 * G * torch.sin(th) + 3 * u) * DT).clamp(-MAX_SPEED, MAX_SPEED)
    return torch.stack([th + w * DT, w], 1)


def observe(s):
    """(cos, sin, scaled speed). Continuous when the angle passes pi."""
    return torch.stack([s[:, 0].cos(), s[:, 0].sin(), s[:, 1] / MAX_SPEED], 1)


def cost(obs, u):
    """0 when upright and still. Works on observations, so a model can use it."""
    th = torch.atan2(obs[:, 1], obs[:, 0])
    return th**2 + 0.1 * (obs[:, 2] * MAX_SPEED) ** 2 + 0.001 * u[:, 0] ** 2


def random_actions(n, T, seed=None):
    """Torques held for 5 steps, which gives larger motions than independent noise."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    u = (torch.rand(n, T // 5 + 1, 1, generator=g) * 2 - 1) * MAX_TORQUE
    return u.repeat_interleave(5, dim=1)[:, :T]


def rollout(s, U):
    """Run the true physics. U: (n, T, 1) -> states (n, T+1, 2)."""
    out = [s]
    for t in range(U.shape[1]):
        out.append(step(out[-1], U[:, t]))
    return torch.stack(out, 1)


_y, _x = torch.meshgrid(torch.linspace(1.3, -1.3, 32), torch.linspace(-1.3, 1.3, 32), indexing="ij")


def render(th):
    """angles (n,) -> images (n, 1, 32, 32) with values in [0, 1]."""
    dx, dy = th.sin()[:, None, None], th.cos()[:, None, None]
    along = (_x * dx + _y * dy).clamp(0, 1)
    d2 = (_x - along * dx) ** 2 + (_y - along * dy) ** 2
    return torch.exp(-d2 / 0.02)[:, None]


def frames(S):
    """states (n, T, 2) -> (n, T-1, 2, 32, 32): each item is (previous, current)
    frame, because a single picture does not show the speed."""
    n, T = S.shape[:2]
    img = render(S[..., 0].reshape(-1)).reshape(n, T, 32, 32)
    return torch.stack([img[:, :-1], img[:, 1:]], 2)

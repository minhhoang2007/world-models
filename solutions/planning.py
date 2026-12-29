"""Part 2. Control the pendulum by planning with the learned model.
Run from the main folder: PYTHONPATH=. python solutions/planning.py     (a few minutes)
"""
import torch
import env
from dynamics import imagine, make_data, train


def plan_cost(model, obs, U):
    """Total imagined cost of each action sequence. obs (n,3), U (n,H,1) -> (n,)"""
    # TODO 1: imagine, then add up env.cost over the H steps.
    P = imagine(model, obs, U)
    n, H = U.shape[:2]
    return env.cost(P.reshape(-1, 3), U.reshape(-1, 1)).reshape(n, H).sum(1)


def cem(score, mean, samples=300, elites=30, iters=4):
    """Cross-entropy method: sample plans, keep the best, refit, repeat.
    score: function (samples, H, 1) -> (samples,), lower is better. mean: (H, 1)."""
    std = torch.full_like(mean, env.MAX_TORQUE)
    for _ in range(iters):
        # TODO 2: sample plans from N(mean, std), clamp to the torque limit,
        # score them, set mean and std from the `elites` cheapest plans.
        U = (mean + std * torch.randn(samples, *mean.shape)).clamp(-env.MAX_TORQUE, env.MAX_TORQUE)
        best = U[score(U).topk(elites, largest=False).indices]
        mean, std = best.mean(0), best.std(0) + 1e-3
    return mean


@torch.no_grad()
def run_mpc(model, s, T=150, H=25):
    """model=None plans with the true dynamics, as a reference."""
    plan, S, A = torch.zeros(H, 1), [s], []
    total = 0.0
    for _ in range(T):
        if model is None:
            def score(U):
                S_ = env.rollout(s.expand(len(U), 2), U)[:, 1:]
                return env.cost(env.observe(S_.reshape(-1, 2)), U.reshape(-1, 1)).reshape(len(U), H).sum(1)
        else:
            def score(U):
                return plan_cost(model, env.observe(s).expand(len(U), 3), U)
        plan = cem(score, plan)
        u = plan[:1]
        total += env.cost(env.observe(s), u).item()
        # TODO 3: take ONE real step with u, then shift the plan by one step
        # (repeat the last action at the end) to warm-start the next search.
        s = env.step(s, u)
        plan = torch.cat([plan[1:], plan[-1:]])
        S.append(s); A.append(u)
    return total, torch.cat(S), torch.cat(A)


def evaluate(model, n=5, H=25):
    """Start hanging down. Count the runs that end balanced at the top."""
    torch.manual_seed(0)
    starts = torch.stack([torch.tensor([3.14159 + d, 0.0]) for d in torch.linspace(-.3, .3, n)])
    runs = [run_mpc(model, s[None], H=H) for s in starts]
    cost = sum(r[0] for r in runs) / n
    up = sum((r[1][-30:, 0].cos() > 0.95).all().item() for r in runs)
    return cost, up, runs


if __name__ == "__main__":
    print("Effect of the amount of data (horizon 25)")
    c, up, _ = evaluate(None)
    print(f"  true physics          cost {c:7.1f}   ends upright {up}/5", flush=True)
    for n in (2, 10, 200):
        O, U = make_data(n, 100, seed=1)
        model = train(O, U, horizon=5, steps=1500)
        c, up, _ = evaluate(model)
        print(f"  model, {n*100:5d} samples  cost {c:7.1f}   ends upright {up}/5", flush=True)
    assert up >= 4, "should swing up almost every time with 20000 samples"

    print("Effect of the horizon (model trained on 20000 samples)")
    for H in (3, 8, 15, 25, 40):
        c, up, _ = evaluate(model, H=H)
        print(f"  H = {H:2d}                cost {c:7.1f}   ends upright {up}/5", flush=True)
    print("OK")

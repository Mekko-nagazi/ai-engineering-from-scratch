import numpy as np

rng = np.random.default_rng(42)

X = rng.uniform(low=1, high=5, size=(200, 2))
y = X[:, 0] + X[:, 1]

w_start = rng.uniform(low=-1, high=1, size=2)
b_start = 0.0


def loss_and_grads(params):
    w, b = params[:2], params[2]
    pred = X @ w + b
    error = pred - y
    loss = np.mean(error ** 2)
    grad_w = (X.T @ error * 2) / len(X)
    grad_b = (2 * error).mean()
    return loss, np.array([grad_w[0], grad_w[1], grad_b])


class GD:
    def __init__(self, lr):
        self.lr = lr

    def step(self, params, grads):
        return params - self.lr * grads


class Momentum:
    def __init__(self, lr, beta=0.9):
        self.lr = lr
        self.beta = beta
        self.v = None

    def step(self, params, grads):
        if self.v is None:
            self.v = np.zeros_like(params)
        self.v = self.beta * self.v + grads
        return params - self.lr * self.v


class Adam:
    def __init__(self, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = np.zeros_like(params)
            self.v = np.zeros_like(params)
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grads
        self.v = self.beta2 * self.v + (1 - self.beta2) * grads ** 2
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


MILESTONES = (0, 25, 50, 100, 250, 500, 1000, 2500, 5000, 20000, 49999)


def race(name, opt, max_steps=50000):
    params = np.array([w_start[0], w_start[1], b_start])
    hit_1e3 = None
    hit_1e9 = None
    samples = {}
    for step in range(max_steps):
        loss, grads = loss_and_grads(params)
        if step in MILESTONES:
            samples[step] = loss
        if hit_1e3 is None and loss < 1e-3:
            hit_1e3 = step
        if loss < 1e-9:
            hit_1e9 = step
            break
        params = opt.step(params, grads)
    loss, _ = loss_and_grads(params)
    return {
        "name": name,
        "samples": samples,
        "hit_1e3": hit_1e3,
        "hit_1e9": hit_1e9,
        "params": params,
        "final_loss": loss,
    }


racers = [
    ("GD lr=0.01", GD(lr=0.01)),
    ("SGD+M lr=0.01", Momentum(lr=0.01)),
    ("Adam lr=0.01", Adam(lr=0.01)),
    ("Adam lr=0.001", Adam(lr=0.001)),
]

results = [race(name, opt) for name, opt in racers]

for r in results:
    print(f"\n=== {r['name']} ===")
    line = "  ".join(f"{s}:{r['samples'][s]:.2e}" for s in MILESTONES if s in r["samples"])
    print(f"  loss: {line}")

print(f"\n{'Racer':<16} {'<1e-3 at step':>13} {'<1e-9 at step':>13} {'final loss':>12}  final w, b")
print("-" * 78)
for r in results:
    h3 = str(r["hit_1e3"]) if r["hit_1e3"] is not None else "never"
    h9 = str(r["hit_1e9"]) if r["hit_1e9"] is not None else "never"
    w, b = r["params"][:2], r["params"][2]
    print(f"{r['name']:<16} {h3:>13} {h9:>13} {r['final_loss']:12.2e}  w={w.round(4)}, b={b:+.4f}")

winner = min((r for r in results if r["hit_1e9"] is not None), key=lambda r: r["hit_1e9"])
w, b = winner["params"][:2], winner["params"][2]
print(f"\nWinner {winner['name']} extrapolation:")
for t in ([7.0, 5.0], [20.0, 30.0], [-3.0, 8.0]):
    print(f"  {t[0]:.0f}+{t[1]:.0f} = {np.array(t) @ w + b:.4f}")

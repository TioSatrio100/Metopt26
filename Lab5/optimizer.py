import numpy as np

DEFAULTS = dict(
    k=30,
    ants=10,
    q=0.1,
    xi=0.85,
    stall=8,
    spread=0.05,
    nm_step=0.05,
    xtol=1e-9,
    ftol=1e-14,
    same=0.1,
    accept=1e-4,
    penalty=1e6,
)


class _Budget(Exception):
    pass


class _Problem:
    def __init__(self, f, bounds, max_nfe, constraints, p):
        b = np.asarray(bounds, float)
        self.f, self.lo, self.hi = f, b[:, 0], b[:, 1]
        self.span = self.hi - self.lo
        self.max_nfe = int(max_nfe)
        self.cons = list(constraints or [])
        self.p = p
        self.nfe = 0
        self.best_x, self.best_f, self.best_key = None, np.inf, np.inf
        self.history, self.path, self.switches, self.snapshots, self.minima = [], [], [], [], []

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def __call__(self, x):
        if self.nfe >= self.max_nfe:
            raise _Budget
        x = self.clip(np.asarray(x, float))
        fx = float(self.f(x))
        viol = sum(max(0.0, float(g(x))) for g in self.cons)
        key = fx + self.p["penalty"] * viol if np.isfinite(fx) else 1e300
        self.nfe += 1
        if key < self.best_key:
            self.best_x, self.best_f, self.best_key = x.copy(), fx, key
            self.path.append((self.nfe, x.copy()))
        self.history.append(self.best_f)
        return key

    def mark(self, label):
        self.switches.append((self.nfe, label))

    def remember(self, x, v):
        if v < self.p["accept"] and all(np.linalg.norm(x - m) > self.p["same"] for m in self.minima):
            self.minima.append(x.copy())

    def result(self):
        return dict(x=self.best_x.copy(), f=float(self.best_f), nfe=self.nfe,
                    history=np.array(self.history), switches=list(self.switches),
                    snapshots=list(self.snapshots), path=list(self.path),
                    minima=list(self.minima))


def _params(extra):
    unknown = set(extra) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"Неизвестные параметры: {unknown}")
    return {**DEFAULTS, **extra}


def _acor(prob, rng, p, handover):
    k, ants = p["k"], p["ants"]
    X = prob.lo + rng.random((k, 2)) * prob.span
    F = np.array([prob(x) for x in X])
    order = np.argsort(F)
    X, F = X[order], F[order]
    rank = np.arange(k)
    w = np.exp(-rank ** 2 / (2 * (p["q"] * k) ** 2))
    w /= w.sum()
    stall = 0
    while True:
        new = np.empty((ants, 2))
        for a in range(ants):
            for d in range(2):
                l = rng.choice(k, p=w)
                sigma = p["xi"] * np.abs(X[:, d] - X[l, d]).sum() / (k - 1)
                new[a, d] = rng.normal(X[l, d], sigma)
        new = prob.clip(new)
        values = np.array([prob(x) for x in new])
        stall = 0 if values.min() < F[0] else stall + 1
        X, F = np.vstack([X, new]), np.concatenate([F, values])
        order = np.argsort(F, kind="stable")[:k]
        X, F = X[order], F[order]
        prob.snapshots.append((prob.nfe, X.copy()))
        spread = np.max(X[:k // 3].std(axis=0) / prob.span)
        if handover and (stall >= p["stall"] or spread < p["spread"]):
            return X[0].copy(), F[0]
        if not handover and np.max(X.std(axis=0) / prob.span) < p["xtol"]:
            return X[0].copy(), F[0]


def _nelder_mead(prob, p, x0, f0=None):
    step = p["nm_step"] * prob.span
    S = [np.asarray(x0, float)]
    for d in range(2):
        v = S[0].copy()
        v[d] += step[d] if v[d] + step[d] <= prob.hi[d] else -step[d]
        S.append(v)
    F = [prob(S[0]) if f0 is None else f0, prob(S[1]), prob(S[2])]
    while True:
        order = np.argsort(F, kind="stable")
        S, F = [S[i] for i in order], [F[i] for i in order]
        size = max(np.max(np.abs(s - S[0]) / prob.span) for s in S[1:])
        if size < p["xtol"] or F[2] - F[0] < p["ftol"]:
            return S[0], F[0]
        c = (S[0] + S[1]) / 2
        xr = prob.clip(c + (c - S[2]))
        fr = prob(xr)
        if fr < F[0]:
            xe = prob.clip(c + 2 * (c - S[2]))
            fe = prob(xe)
            S[2], F[2] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[1]:
            S[2], F[2] = xr, fr
        else:
            base = xr if fr < F[2] else S[2]
            xc = c + 0.5 * (base - c)
            fc = prob(xc)
            if fc < min(fr, F[2]):
                S[2], F[2] = xc, fc
            else:
                for i in (1, 2):
                    S[i] = S[0] + 0.5 * (S[i] - S[0])
                    F[i] = prob(S[i])


def _run(cycle, f, bounds, max_nfe, seed, constraints, params):
    p = _params(params)
    rng = np.random.default_rng(seed)
    prob = _Problem(f, bounds, max_nfe, constraints, p)
    try:
        while True:
            cycle(prob, rng, p)
    except _Budget:
        pass
    return prob.result()


def _hybrid_cycle(prob, rng, p):
    prob.mark("ACOR")
    x, v = _acor(prob, rng, p, handover=True)
    prob.mark("NM")
    prob.remember(*_nelder_mead(prob, p, x, v))


def _acor_cycle(prob, rng, p):
    prob.mark("ACOR")
    prob.remember(*_acor(prob, rng, p, handover=False))


def _nm_cycle(prob, rng, p):
    prob.mark("NM")
    prob.remember(*_nelder_mead(prob, p, prob.lo + rng.random(2) * prob.span))


def optimize(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    return _run(_hybrid_cycle, f, bounds, max_nfe, seed, constraints, params)


def optimize_acor(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    return _run(_acor_cycle, f, bounds, max_nfe, seed, constraints, params)


def optimize_nm(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    return _run(_nm_cycle, f, bounds, max_nfe, seed, constraints, params)

"""Check simultaneous error models against dense GLS in absolute coordinates."""
import json
import numpy as np
from secore.se_reliability import review_linearized


def check(seed):
    rng = np.random.default_rng(seed)
    n, k, m = 7, 2, 36
    h = rng.normal(size=(m, n))
    x = rng.normal(size=n)
    bias = rng.normal(size=m)
    z = rng.normal(size=m)
    w = 10.**rng.uniform(-2., 2., size=m)
    order = rng.permutation(m)
    cov = np.eye(m)
    blocks = []
    for rows in (order[:10], order[10:22], order[22:32]):
        root = rng.normal(size=(len(rows), len(rows)))
        c = np.eye(len(rows)) + root @ root.T
        c /= np.sqrt(np.outer(c.diagonal(), c.diagonal()))
        cov[np.ix_(rows, rows)] = c
        blocks.append((rows, c))
    mask = np.arange(m) % 3 == 0
    sigma = .12
    std = np.where(mask, 3., 1.) * sigma / np.sqrt(w)
    cov *= np.outer(std, std)
    w[order[::8]] = 0.
    offsets = np.eye(k+1)[(np.arange(m)//3) % (k+1), :k]
    a = np.column_stack([h, offsets])
    mean = rng.normal(size=n)
    tau = np.where(np.arange(n) % 2 == 0, .04, np.inf)
    ids = rng.permutation(n)[:5]
    r = review_linearized(h, w, x, z-h@x, noise_scale=sigma, known_bias=bias, correlations=blocks,
                          bias_design=offsets, prior_mean=mean, prior_std=tau, pseudo_mask=mask,
                          pseudo_scale=3., states=ids)
    result = []
    for j, fit in enumerate((r.data_only, r.without_pseudo, r.fit)):
        live = (w > 0.) & (~mask if j < 2 else True)
        aa = a[live]
        left = np.linalg.solve(cov[np.ix_(live, live)], aa).T
        prior = np.diag(np.r_[1./tau**2, np.zeros(k)]) if j else np.zeros((n+k, n+k))
        gain = left @ aa + prior
        ref = np.linalg.solve(gain, left @ (z-bias)[live]+prior @ np.r_[mean, np.zeros(k)])
        err = abs(ref-np.r_[fit.x, fit.offsets])
        sd = np.sqrt(np.linalg.inv(gain).diagonal()[ids])
        result.append([max(err[:n]), max(err[n:]), max(abs(fit.uncertainty.std_error/sd-1.))])
    return np.asarray(result)


if __name__ == "__main__":
    errors = np.array([check(i) for i in range(100)])
    assert errors.max() < 1.e-9
    for name, values in zip(("data_only", "without_pseudo", "fit"), errors.max(axis=0)):
        print(json.dumps(dict(stage=name, samples=len(errors), state_error=values[0],
                              offset_error=values[1], relative_std_error=values[2])))

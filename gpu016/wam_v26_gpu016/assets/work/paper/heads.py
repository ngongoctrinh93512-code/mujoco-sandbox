"""Swap-WAM E.3/E.4, torch 2.4. No video decoder or policy checkpoint required.

x[n,a,d] concatenates observable history and the specified action features.
Selector x can additionally include proprioception. Never include observed
futures here. ReturnHead receives *imagined* features [n,a,f] or [n,a,k,f].
All forward calls are differentiable. The fit helpers use detached, cached
inputs and train only the heads, never the conditional dynamics model.
"""
import torch
from torch import nn
from torch.nn import functional as F


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _x(x, d):
    _check(x.ndim == 3 and min(x.shape) > 0 and x.shape[-1] == d,
           'x must have shape [n, actions, x_dim]')


def _mask(x, mask):
    if mask is None:
        return torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
    m = torch.as_tensor(mask, device=x.device).detach()
    _check(m.shape == x.shape[:2] and ((m == 0) | (m == 1)).all(), 'expected a binary [n, actions] mask')
    return m.bool()


class _Critic(nn.Module):
    """Equal trainable counts. The common learned feature is Bx+c.

    For ReturnHead the final slot is y+Bx+c. This is an exact affine
    reparameterization of GELU(W[x,y]+b): Bx+c folds into the first affine
    layer. DirectCritic has Bx+c in that slot and needs no future at all.
    Report the dynamics backbone's separate cost when comparing the two.
    """
    def __init__(self, x_dim, future_dim, hidden=64):
        super().__init__()
        _check(min(x_dim, future_dim, hidden) > 0, 'dimensions must be positive')
        self.config = dict(x_dim=int(x_dim), future_dim=int(future_dim), hidden=int(hidden))
        self.ha = nn.Linear(x_dim, future_dim)
        self.readout = nn.Sequential(nn.Linear(x_dim + future_dim, hidden),
                                     nn.GELU(), nn.Linear(hidden, 1))

    def _prob(self, x, y):
        return self.readout(torch.cat((x, y), -1)).squeeze(-1).sigmoid()


class ReturnHead(_Critic):
    def forward(self, x, future):
        _x(x, self.config['x_dim'])
        _check(future.ndim in (3, 4) and future.shape[:2] == x.shape[:2]
               and future.shape[-1] == self.config['future_dim'], 'expected future [n,a,f] or [n,a,k,f]')
        if future.ndim == 3:
            return self._prob(x, self.ha(x) + future)
        k = future.shape[2]
        _check(k > 0, 'need at least one conditional future')
        xx = x.unsqueeze(2).expand(-1, -1, k, -1)
        # Equation (22) averages probabilities, not logits or input features.
        return self._prob(xx, self.ha(x).unsqueeze(2) + future).mean(2)


class DirectCritic(_Critic):
    def forward(self, x):
        _x(x, self.config['x_dim'])
        return self._prob(x, self.ha(x))


class Selector(nn.Module):
    def __init__(self, x_dim, n_actions, hidden=64, embed_dim=8):
        super().__init__()
        _check(min(x_dim, n_actions, hidden, embed_dim) > 0, 'dimensions must be positive')
        self.config = dict(x_dim=int(x_dim), n_actions=int(n_actions),
                           hidden=int(hidden), embed_dim=int(embed_dim))
        self.skill = nn.Embedding(n_actions, embed_dim)
        self.mlp = nn.Sequential(nn.Linear(x_dim + embed_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def log_probs(self, x, mask):
        _x(x, self.config['x_dim'])
        _check(x.shape[1] == self.config['n_actions'], 'wrong skill count or ordering')
        ok = _mask(x, mask)
        _check(ok.any(1).all(), 'all-infeasible row requires the approved external fallback')
        emb = self.skill.weight.unsqueeze(0).expand(len(x), -1, -1)
        obs = x.masked_fill(~ok.unsqueeze(-1), 0.)
        logits = self.mlp(torch.cat((obs, emb), -1)).squeeze(-1)
        return F.log_softmax(logits.masked_fill(~ok, -torch.inf), -1)

    def forward(self, x, mask):
        return self.log_probs(x, mask).exp()


def _fixed(t, like):
    return torch.as_tensor(t, device=like.device, dtype=like.dtype).detach()


def _distribution(target, mask, mu, like):
    t = _fixed(target, like)
    _check(t.shape == mask.shape and (t >= 0).all() and (t[~mask] == 0).all()
           and torch.allclose(t.sum(1), torch.ones_like(t[:, 0]), atol=1e-6),
           'invalid target distribution or positive mass outside feasible support')
    w = torch.ones_like(t[:, 0]) if mu is None else _fixed(mu, like)
    _check(w.shape == (len(t),) and torch.isfinite(w).all() and (w >= 0).all()
           and w.sum() > 0, 'mu must be nonnegative with positive total mass')
    return t, w / w.sum()


def _row_kl(logp, t):
    # Never evaluate 0 * (-inf) on masked slots.
    return (torch.xlogy(t, t) - t * logp.masked_fill(t == 0, 0.)).sum(-1)


def masked_kl(probs, target, mask, mu=None):
    """Equation (24), weighted KL(target || predicted), no gradient into target."""
    _check(probs.ndim == 2, 'expected probability matrix')
    valid = _mask(probs, mask)
    t, w = _distribution(target, valid, mu, probs)
    _check((probs >= 0).all() and (probs[~valid] == 0).all()
           and torch.allclose(probs.sum(1), torch.ones_like(probs[:,0]), atol=1e-6),
           'predictions must be normalized on the feasible support')
    return w @ _row_kl(probs.masked_fill(t == 0, 1.).log(), t)


def _design(q, M, v, p, indices, z):
    M, v, p, z = (_fixed(t, q) for t in (M, v, p, z))
    idx = torch.as_tensor(indices, device=q.device).detach()
    _check(q.ndim == 2 and M.ndim == 3 and M.shape[1:] == q.shape, 'M must be [atoms,n,actions]')
    _check(v.shape == p.shape == (len(M),) and torch.isfinite(v).all()
           and (p >= 0).all() and torch.isclose(p.sum(), p.new_tensor(1.), atol=1e-6)
           and (p[v != 0] > 0).all(), 'invalid fixed design probabilities or coefficients')
    _check(idx.ndim == 2 and idx.shape[1] == 2 and len(idx) > 0 and idx.shape == z.shape
           and idx.dtype in (torch.int32, torch.int64) and (idx >= 0).all() and (idx < len(M)).all(),
           'indices and signed outcomes z must be [independent pairs,2]')
    idx = idx.long()
    _check((p[idx] > 0).all() and torch.isfinite(z).all() and torch.isfinite(M).all(),
           'impossible draw or non-finite comparison')
    return M, v, p, idx, z


def _variance(q, M, v, p, idx, z):
    centers = torch.einsum('tna,na->t', M, q)
    u = (v[idx] / p[idx]) * (z - centers[idx])
    return 0.5 * (u[:, 0] - u[:, 1]).square().mean()


def comparison_variance_loss(q, M, v, p, indices, z):
    """Equation (23). Each row of indices,z records TWO independent draws.

    M[t] is a signed matrix (a direct pair, swap, or other contrast). z
    contains the realized signed outcomes, not the raw branch labels.
    Each pair must come from the same frozen design, not audit data.
    This function cannot check stochastic independence from indices alone.
    """
    return _variance(q, *_design(q, M, v, p, indices, z))


def _train(model, n, step, epochs, lr, batch_size, seed):
    _check(n > 0 and epochs > 0 and lr > 0, 'empty training set or nonpositive epochs/lr')
    batch = n if batch_size is None else int(batch_size)
    _check(batch > 0, 'batch_size must be positive')
    rng = torch.Generator(device='cpu').manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    model.train()
    device = next(model.parameters()).device
    for _ in range(epochs):
        order = torch.randperm(n, generator=rng) if batch < n else torch.arange(n)
        mean = 0.
        for tr in order.split(batch):
            opt.zero_grad(set_to_none=True)
            loss = step(tr.to(device), rng, batch < n)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite objective')
            loss.backward()
            opt.step()
            mean += float(loss.detach()) * len(tr) / n
        losses.append(mean)
    model.eval()
    return losses


def fit_return(model, x, labels, future=None, mask=None, *, epochs=100, lr=.003,
               batch_size=None, design=None, lambda_var=0., seed=0):
    """Train on detached features. labels[n,a] are binary or soft targets.

    NaN denotes missing supervision. Optional design keys are the arguments
    of comparison_variance_loss other than q. A minibatch samples labeled rows
    and independent pairs separately, retaining all histories of each contrast.
    """
    _check(isinstance(model, _Critic) and (isinstance(model, ReturnHead) == (future is not None)),
           'ReturnHead needs a future; DirectCritic accepts x alone')
    _check(lambda_var >= 0 and (lambda_var == 0 or design is not None), 'missing variance design')
    x = _fixed(x, next(model.parameters()))
    _x(x, model.config['x_dim'])
    allowed = _mask(x, mask)
    x = x.masked_fill(~allowed.unsqueeze(-1), 0.)
    t = _fixed(labels, x)
    _check(t.shape == x.shape[:2], 'labels must have shape [n,actions]')
    present = allowed & ~t.isnan()
    _check(present.any() and ((t[present] >= 0) & (t[present] <= 1)).all(), 'need observed labels in [0,1]')
    valid_rows = present.any(1).nonzero().flatten()
    if future is not None:
        future = _fixed(future, x)
        _check(future.ndim in (3,4) and future.shape[:2] == x.shape[:2], 'future shape mismatch')
        missing = (~allowed).reshape(*allowed.shape, *([1] * (future.ndim-2)))
        future = future.masked_fill(missing, 0.)
    frozen = None
    if lambda_var:
        frozen = _design(t, **design)
        _check((frozen[0][:,~allowed] == 0).all(), 'comparison atom touches an infeasible action')

    def predict(rows):
        return model(x[rows]) if future is None else model(x[rows], future[rows])

    def step(ids, rng, mini):
        b = valid_rows[ids]
        take = present[b]
        qb = predict(b)
        # Unbiased row-sampling weight even with unequal counts of valid labels.
        loss = F.binary_cross_entropy(qb[take], t[b][take], reduction='sum')
        loss = loss * len(valid_rows) / (len(b) * present.sum())
        if frozen is not None:
            M, v, p, idx, z = frozen
            if mini:
                sel = torch.randint(len(idx), (len(ids),), generator=rng).to(idx.device)
                idx, z = idx[sel], z[sel]
            atoms, inverse = torch.unique(idx, return_inverse=True)
            contrasts = M[atoms]
            rows = (contrasts != 0).any(0).any(1)
            _check(rows.any(), 'empty sampled contrasts')
            lv = _variance(predict(rows), contrasts[:, rows], v[atoms], p[atoms], inverse, z)
            loss = loss + lambda_var * lv
        return loss

    return _train(model, len(valid_rows), step, epochs, lr, batch_size, seed)


def fit_selector(model, x, target, mask, *, mu=None, epochs=100, lr=.003,
                 batch_size=None, seed=0):
    """Distill fixed probability targets. Recompute D from model(x, mask) before audit."""
    _check(isinstance(model, Selector), 'expected Selector')
    x = _fixed(x, next(model.parameters()))
    allowed = _mask(x, mask)
    t, w = _distribution(target, allowed, mu, x)

    def step(ids, rng, mini):
        logp = model.log_probs(x[ids], allowed[ids])
        return (w[ids] @ _row_kl(logp, t[ids])) * (len(x) / len(ids))

    return _train(model, len(x), step, epochs, lr, batch_size, seed)


_CLASSES = {cls.__name__:cls for cls in (ReturnHead, DirectCritic, Selector)}


def save_head(model, path):
    """Only tensors and construction parameters are saved. No optimizer or training data."""
    _check(type(model) in _CLASSES.values(), 'unsupported head type')
    torch.save(dict(version=1, kind=type(model).__name__, config=model.config,
                    state=model.state_dict()), path)


def load_head(path, device='cpu'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    _check(checkpoint['version'] == 1 and checkpoint['kind'] in _CLASSES, 'unknown checkpoint')
    model = _CLASSES[checkpoint['kind']](**checkpoint['config'])
    model.to(dtype=next(iter(checkpoint['state'].values())).dtype)
    model.load_state_dict(checkpoint['state'], strict=True)
    return model.to(device).eval()

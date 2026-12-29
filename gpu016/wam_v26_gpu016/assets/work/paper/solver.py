"""Sparse, single-decision Swap-WAM solver. NumPy and SciPy only.

pi[i,j] is conditional on history i; D=mu[:,None]*(pi-pi0) is JOINT.
Matrix columns are flattened in C order, including masked zero-probability
cells. Row atoms are signed contrasts. No outcomes are collected here.

Evidence coverage and upper bounds on residual second moments are caller
assumptions. If empirical, (16) is a proposal score only. Lock the resulting
probabilities, draws, centers and sample size before independent evaluation.
"""
from itertools import combinations
import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog
from scipy.special import kl_div


class InconsistentEvidence(ValueError):
    """The interval constraints have no intersection with the return box."""


class OutsideSpan(ValueError):
    """The requested change has no executable decomposition."""


def dictionary(mask, swaps=True, pairs=None, swap_pairs=None):
    """Build sparse T and (i,h,a,b) keys; h=-1 for a direct pair.

    T_t Q is Q[i,a]-Q[i,b], minus the same gap at h for a swap.
    pairs specifies oriented action pairs. swap_pairs limits history pairs.
    Without lists, use all supported pairs (higher action index first).
    """
    mask = np.asarray(mask, dtype=bool)
    n,m = mask.shape
    pairs = ([(a,b) for a in range(m) for b in range(a)]
             if pairs is None else list(pairs))
    if any(not (0 <= a < m and 0 <= b < m and a != b) for a,b in pairs):
        raise ValueError("invalid action pair")
    keys, indices, values, ptr = [], [], [], [0]
    def add(i,h):
        for a,b in pairs:
            if not (mask[i,a] and mask[i,b]):
                continue
            if h >= 0 and not (mask[h,a] and mask[h,b]):
                continue
            keys.append((int(i),int(h),int(a),int(b)))
            indices.extend([i*m+a,i*m+b])
            values.extend([1.,-1.])
            if h >= 0:
                indices.extend([h*m+a,h*m+b])
                values.extend([-1.,1.])
            ptr.append(len(values))
    for i in range(n):
        add(i,-1)
    if swaps:
        for i,h in (combinations(range(n),2) if swap_pairs is None else swap_pairs):
            if not (0 <= i < n and 0 <= h < n and i != h):
                raise ValueError("invalid history pair")
            add(i,h)
    return sp.csr_matrix((values,indices,ptr),shape=(len(keys),n*m),dtype=float), keys


def _matrix(A):
    a = sp.csr_matrix(A,dtype=float,copy=True)
    a.sum_duplicates()
    a.eliminate_zeros()
    if not np.isfinite(a.data).all():
        raise ValueError("nonfinite matrix")
    return a


def _vec(x,n,name):
    a = np.asarray(x,float)
    if a.ndim == 0:
        a = np.full(n,float(a))
    a = a.ravel()
    if len(a)!=n or not np.isfinite(a).all():
        raise ValueError("invalid "+name)
    return a


def _lp(c,**kw):
    res = linprog(c,method="highs",options={
        "primal_feasibility_tolerance":1.e-9,
        "dual_feasibility_tolerance":1.e-9},**kw)
    if res.status != 2 and not res.success:
        raise RuntimeError("HiGHS: "+res.message)
    return res


def _evidence(M,h,r,n):
    M = _matrix(M)
    if M.shape[1]!=n:
        raise ValueError("evidence cell count mismatch")
    h,r = _vec(h,M.shape[0],"h"),_vec(r,M.shape[0],"r")
    if np.any(r<0):
        raise ValueError("negative evidence radius")
    return M,h,r


def _lower(D,M,h,r):
    # (6),(7). HiGHS marginals yield the maximizing signed evidence weights.
    d = np.asarray(D,float).ravel()
    H = sp.vstack([M,-M],format="csr")
    res = _lp(d,A_ub=H,b_ub=np.r_[h+r,r-h],bounds=(0.,1.))
    if not res.success:
        raise InconsistentEvidence("empty evidence set")
    a = res.ineqlin.marginals
    w = a[:len(h)]-a[len(h):]
    dual = float(h@w-r@abs(w)-np.maximum(M.T@w-d,0.).sum())
    if abs(res.fun-dual)>1.e-7:
        raise RuntimeError("equation (7) primal-dual gap")
    return dual,w


def interval(D,M,h,r):
    """Sharp endpoints [L(D),-L(-D)] over (6); raises if empty."""
    d = np.asarray(D,float)
    M,h,r = _evidence(M,h,r,d.size)
    return _lower(d,M,h,r)[0],-_lower(-d,M,h,r)[0]


def decompose(D,T,s):
    """Return minimum weighted-l1 signed coefficients v in (12)."""
    T = _matrix(T)
    d = _vec(D,T.shape[1],"D")
    s = _vec(s,T.shape[0],"s")
    if np.any(s<0):
        raise ValueError("negative atom cost")
    scale = float(abs(d).max())
    if not scale:
        return np.zeros(len(s))
    if not len(s):
        raise OutsideSpan("empty dictionary")
    res = _lp(np.r_[s,s],A_eq=sp.hstack([T.T,-T.T],format="csr"),b_eq=d/scale)
    if not res.success:
        raise OutsideSpan("not executable by this dictionary")
    v = (res.x[:len(s)]-res.x[len(s):])*scale
    if abs(T.T@v-d).max()>1.e-9:
        raise OutsideSpan("numerical reconstruction failed")
    dual = res.eqlin.marginals
    if np.max(abs(T@dual)-s)>1.e-7 or abs(s@abs(v)-d@dual)>1.e-7:
        raise RuntimeError("equation (12) primal-dual gap")
    return v


def _baseline(pi0,mu,T):
    a = np.asarray(pi0,float)
    n,m = a.shape
    mass = _vec(mu,n,"mu")
    if (np.any(a<0) or not np.isfinite(a).all() or
            not np.allclose(a.sum(1),1,rtol=0,atol=2.e-7) or
            np.any(mass<=0) or abs(mass.sum()-1)>2.e-7):
        raise ValueError("invalid baseline probabilities or history masses")
    T = _matrix(T)
    if T.shape[1]!=n*m or T[:,a.ravel()==0].nnz:
        raise ValueError("unsupported executable atom")
    sums = T@sp.kron(sp.eye(n),np.ones((m,1)),format="csr")
    if np.any(abs(sums.data)>1.e-12) or np.any(np.diff(T.indptr)==0):
        raise ValueError("audit atoms must be nonzero and row-mass preserving")
    return a/a.sum(1,keepdims=True),mass/mass.sum(),T


def _costs(T,b,sbar,N,delta,omega):
    if not (int(N)==N and N>=1 and 0<delta<1 and 0<omega<1):
        raise ValueError("invalid budget, delta or omega")
    d = np.asarray(abs(T).sum(axis=1)).ravel()/2
    b = np.clip(_vec(0 if b is None else b,len(d),"b"),-d,d)
    k = d+abs(b)
    s = k if sbar is None else _vec(sbar,len(d),"sbar")
    if np.any(s<0):
        raise ValueError("negative residual bound")
    ell = np.log(2./delta)
    eta = 2*s*np.sqrt(2*ell/(N*(1-omega))) + 8*k*ell/(3*N*omega)
    return b,k,s,eta


def _probability(v,s,k,omega):
    main,guard = abs(v)*s,abs(v)*k
    if not guard.sum():
        return np.zeros_like(v)
    p = guard/guard.sum()
    if main.sum():
        p = (1-omega)*main/main.sum()+omega*p
    if np.any((v!=0)&(p<=0)):
        raise ArithmeticError("inactive sampling probability")
    return p/p.sum()


def _margin(M,h,r,T,eta):
    # (18)-(19). A single slack tests feasibility of U intersect B_N.
    q,n = M.shape
    B = sp.vstack([M,-M,T,-T],format="csr")
    A = sp.hstack([B,np.r_[np.zeros(2*q),-np.ones(2*len(eta))][:,None]],format="csr")
    res = _lp(np.r_[np.zeros(n),1.],A_ub=A,b_ub=np.r_[h+r,r-h,eta,eta],
              bounds=[(0,1)]*n+[(0,None)])
    if not res.success:
        raise InconsistentEvidence("empty evidence set")
    return float(res.fun)


def _baseline_result(pi0,b,reason,margin=None):
    return dict(pi=pi0.copy(),D=np.zeros_like(pi0),b=b,v=np.zeros_like(b),
                p=np.zeros_like(b),lower=0.,radius=0.,objective=0.,kl=0.,
                abstain=True,reason=reason,margin=margin,reconstruction_linf=0.)


def rebuild(pi,pi0,mu,T,b,sbar,N,delta=.05,omega=.2,M=None,h=None,r=None,tau=.01):
    """Recompute actual D and minimize the (14) penalty after fitting.

    Without evidence, return an unscored empirical proposal. With evidence,
    require positive (16) for the fitted policy. Never audit a stale v.
    """
    pi0,mu,T = _baseline(pi0,mu,T)
    b,k,s,eta = _costs(T,b,sbar,N,delta,omega)
    pi = np.asarray(pi,float)
    if not np.isfinite(tau) or tau<=0:
        raise ValueError("tau must be positive")
    def stop(reason):
        return _baseline_result(pi0,b,reason)
    if (pi.shape!=pi0.shape or not np.isfinite(pi).all() or np.any(pi<0)
            or np.any(pi[pi0==0]!=0) or np.max(abs(pi.sum(1)-1))>2.e-7):
        return stop("invalid_or_unsupported_policy")
    pi = pi/pi.sum(1,keepdims=True)
    D = mu[:,None]*(pi-pi0)
    if np.max(abs(D))<=1.e-14:
        return stop("zero_update")
    try:
        v = decompose(D,T,eta)
    except OutsideSpan:
        return stop("outside_audit_span")
    prob = _probability(v,s,k,omega)
    radius = float(eta@abs(v)/2)
    kl = float((mu[:,None]*kl_div(pi,pi0)).sum())
    recon = float(abs(T.T@v-D.ravel()).max())
    out = dict(pi=pi,D=D,b=b,v=v,p=prob,radius=radius,lower=None,objective=None,
               kl=kl,abstain=False,reason="unscored_proposal",reconstruction_linf=recon)
    if M is not None:
        M,h,r = _evidence(M,h,r,D.size)
        try:
            lower,w = _lower(D,M,h,r)
        except InconsistentEvidence:
            return stop("empty_evidence")
        objective = float(lower-2*radius-tau*kl)
        if objective<=1.e-12:
            return stop("nonpositive_fitted_objective")
        out.update(lower=lower,w=w,objective=objective,reason="positive_objective")
    return out


def _joint(pi0,mu,M,h,r,T,eta,tau,tol,max_iter):
    """Adaptive LP outer approximation of (B.2), including the KL cost.

    For each cell use f(x)=x log(x/p0)-x+p0. Its epigraph implies
    u >= x log(t)+p0*(1-t) for every t>0. At a trial x add the tangent
    at t=x/p0. Relaxed LP gives an upper bound. Re-evaluate exact KL and
    feasible evidence dual to retain an achieved lower objective.
    """
    p0 = (pi0*mu[:,None]).ravel()
    n,m,q = p0.size,len(eta),len(h)
    # Variables: P, v+, v-, w+, w-, z (box slack), u (KL epigraph).
    c = np.r_[np.zeros(n),eta,eta,r-h,r+h,np.ones(n),tau*np.ones(n)]
    eye = sp.eye(n,format='csr')
    eq = sp.hstack([eye,-T.T,T.T,sp.csr_matrix((n,2*q+2*n))],format='csr')
    ub = sp.hstack([-eye,sp.csr_matrix((n,2*m)),M.T,-M.T,-eye,
                    sp.csr_matrix((n,n))],format='csr')
    rhs = -p0
    lim = np.where(p0>0,np.repeat(mu,pi0.shape[1]),0.)
    bounds = [(0,float(z)) for z in lim]+[(0,None)]*(len(c)-n)
    best,upper,sol = 0.,np.inf,pi0.copy()
    for it in range(1,max_iter+1):
        res = _lp(c,A_eq=eq,b_eq=p0,A_ub=ub,b_ub=rhs,bounds=bounds)
        if not res.success:
            raise RuntimeError("baseline should be feasible in (B.2)")
        upper = min(upper,float(-res.fun))
        x = res.x[:n]
        v = res.x[n:n+m]-res.x[n+m:n+2*m]
        j = n+2*m
        w = res.x[j:j+q]-res.x[j+q:j+2*q]
        d = T.T@v
        law = (p0+d).reshape(pi0.shape)
        law = np.maximum(law,0)
        pi = law/law.sum(1,keepdims=True)
        kl = kl_div(pi,pi0)*mu[:,None]
        score = float(h@w-r@abs(w)-np.maximum(M.T@w-d,0).sum()
                      -eta@abs(v)-tau*kl.sum())
        if score>best:
            best,sol = score,pi.copy()
        if best>1.e-12 and upper-best<=tol:
            break
        gaps = kl_div(np.maximum(x,0),p0)-res.x[-n:]
        idx = np.flatnonzero((p0>0)&(gaps>1.e-10))
        if not len(idx):
            break
        ratio = np.maximum(1.e-14,x[idx]/p0[idx])
        t = np.arange(len(idx))
        extra = sp.csr_matrix((np.r_[np.log(ratio),-np.ones(len(idx))],
                                (np.r_[t,t],np.r_[idx,len(c)-n+idx])),
                               shape=(len(idx),len(c)))
        ub = sp.vstack((ub,extra),format='csr')
        rhs = np.r_[rhs,p0[idx]*(ratio-1)]
    return sol,upper,it


def solve(pi0,mu,M,h,r,T,b,sbar,N,delta=.05,omega=.2,tau=.01,
          tol=1.e-7,max_iter=45):
    """Joint solve of (16) with the exact LP separation test (18).

    objective is evaluated at the returned feasible policy. upper_bound and
    optimality_gap give the finite solver tolerance independently of any
    statistical assumption. Abstention always restores the original policy.
    """
    if not (np.isfinite(tau) and tau>0 and tol>0 and max_iter>=1):
        raise ValueError("invalid solver settings")
    pi0,mu,T = _baseline(pi0,mu,T)
    M,h,r = _evidence(M,h,r,pi0.size)
    b,k,s,eta = _costs(T,b,sbar,N,delta,omega)
    try:
        margin = _margin(M,h,r,T,eta)
    except InconsistentEvidence:
        return _baseline_result(pi0,b,"empty_evidence")
    if margin<=1.e-10:
        return _baseline_result(pi0,b,"no_separation",margin)
    pi,upper,it = _joint(pi0,mu,M,h,r,T,eta,tau,tol,max_iter)
    out = rebuild(pi,pi0,mu,T,b,s,N,delta,omega,M,h,r,tau)
    gap = max(0.,float(upper-out["objective"]))
    if upper+1.e-7<out["objective"]:
        raise ArithmeticError("violated relaxation bound")
    out.update(margin=margin,upper_bound=upper,optimality_gap=gap,
               converged=bool(gap<=tol),iterations=it)
    return out


def sample(p,N,seed):
    """Draw N iid atom indices with replacement from the locked design."""
    p = np.asarray(p,float).ravel()
    if (not np.isfinite(p).all() or np.any(p<0) or abs(p.sum()-1)>1.e-9
            or int(N)!=N or N<1):
        raise ValueError("invalid sampling design or abstention")
    return np.random.default_rng(seed).choice(len(p),size=int(N),p=p/p.sum())


def audit(v,p,b,T,indices,z,delta=.05,D=None):
    """Equation (9) and empirical Bernstein lower bound (21).

    z must be the signed contrast outcome for each pre-drawn index. If D
    is provided, deduct the worst possible negative reconstruction residual.
    Multiple predeclared tests require allocating delta outside this routine.
    """
    T = _matrix(T)
    n = T.shape[0]
    v,p = _vec(v,n,"v"),_vec(p,n,"p")
    b,k,_,_ = _costs(T,b,None,2,delta,.5)
    active = v!=0
    idx = np.asarray(indices)
    if (not np.any(active) or np.any(p<0) or abs(p.sum()-1)>1.e-9 or
            np.any(p[active]<=0) or idx.ndim!=1 or len(idx)<2 or
            idx.dtype.kind not in 'iu' or np.any(idx<0) or np.any(idx>=n)
            or np.any(p[idx]<=0)):
        raise ValueError("invalid frozen draw or audit probabilities")
    N = len(idx)
    z = _vec(z,N,"z")
    if np.any(abs(z)>k[idx]-abs(b[idx])+1.e-10):
        raise ValueError("contrast exceeds bounded branch return range")
    X = b@v+(v[idx]/p[idx])*(z-b[idx])
    K = float(np.max(abs(v[active])*k[active]/p[active]))
    mean,var = float(X.mean()),float(X.var(ddof=1))
    ell = np.log(2./delta)
    radius = float(np.sqrt(2*var*ell/N)+14*K*ell/(3*(N-1)))
    penalty = 0. if D is None else float(
        np.maximum(T.T@v-_vec(D,T.shape[1],"D"),0).sum())
    lcb = mean-radius-penalty
    return dict(mean=mean,var=var,K=K,radius=radius,lcb=lcb,passed=bool(lcb>0),
                X=X,N=N,residual_penalty=penalty)

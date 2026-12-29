"""Frozen two-bit routing diagnostic. Only NumPy is required.

evaluate(sites, history_signs, predicted_signs, Y) returns JSON-ready results.
Each bit says a detour used less energy than straight flight. Inputs must be
fixed independently of Y. The calculation never fits a threshold or a policy.
Running the file directly tests synthetic cases only.
"""
from collections import Counter, defaultdict
from itertools import combinations, product
from math import comb
import json
import numpy as np


OFFSETS = (0, -30, 30)
BOOT_SEED = 82903
BOOT_REPS = 5000


def _inputs(x, name, shape):
    arr = np.asarray(x)
    if arr.shape != shape or not np.all((arr == 0) | (arr == 1)):
        raise ValueError("%s must be binary, shape %s" % (name, shape))
    return arr.astype(np.int64)


def _choice(bits, mode):
    left, right = bits.T
    return {
        'zero': np.zeros(len(bits), dtype=int),
        'negative_only': left.copy(),
        'positive_only': 2 * right,
        'negative_first': np.where(left, 1, 2 * right),
        'positive_first': np.where(right, 2, left),
    }[mode]


def _curve(ref, totals, repeats, mode):
    """Exact counts by (Hamming distance, passed) with both bits shared over repeats."""
    n = len(ref)
    dp = {(0, 0): 1}
    local = np.array(list(product((0, 1), repeat=2)), dtype=int)
    chosen = _choice(local, mode)
    for i in range(n):
        # Keep multiplicities even when different bit patterns choose one route.
        cost = np.count_nonzero(local != ref[i], axis=1)
        terms = Counter(zip(cost.tolist(), totals[i, chosen].tolist()))
        nxt = defaultdict(int)
        for (k, score), count in dp.items():
            for (dk, ds), mult in terms.items():
                nxt[k + dk, score + ds] += count * mult
        dp = nxt
    denom = n * repeats
    curves = []
    hist = [{} for _ in range(2*n+1)]
    for (k, score), count in sorted(dp.items()):
        hist[k][score] = count
    for k, frequency in enumerate(hist):
        count = sum(frequency.values())
        if count != comb(2*n, k):
            raise ArithmeticError("incorrect number of flip masks")
        avg = sum(s * c for s, c in frequency.items()) / count
        lo, hi = min(frequency), max(frequency)
        curves.append(dict(k=k, masks=count, mean_passed=avg, mean_rate=avg/denom,
                           worst_passed=lo, worst_rate=lo/denom,
                           best_passed=hi, best_rate=hi/denom,
                           count_histogram={str(s): c for s, c in frequency.items()}))
    return curves


def evaluate(sites, history_signs, predicted_signs, Y):
    """Use the supplied station order and never tune on the test outcomes.

    signs: (n,2) booleans ordered -30 then +30, strictly lower Wh than 0.
    Y: (r,n,3) binary pass indicators in action order (0,-30,+30).
    One two-bit vector applies to every repeat of its site. The reference for
    all Hamming distances is history, not the action with best test outcomes.
    """
    sites = [str(s) for s in sites]
    n = len(sites)
    if not n or len(set(sites)) != n:
        raise ValueError("sites must be nonempty and distinct")
    hist = _inputs(history_signs, "history_signs", (n, 2))
    pred = _inputs(predicted_signs, "predicted_signs", (n, 2))
    Y = np.asarray(Y)
    if Y.ndim != 3 or not Y.shape[0]:
        raise ValueError("Y must have at least one repeat")
    r = len(Y)
    Y = _inputs(Y, "Y", (r, n, 3))
    totals = Y.sum(0)
    prefixes = [s.split('_')[0] for s in sites]
    unique, groups = np.unique(prefixes, return_inverse=True)
    rng = np.random.default_rng(BOOT_SEED)
    weights = rng.multinomial(len(unique), np.full(len(unique), 1/len(unique)),
                              size=BOOT_REPS)[:, groups]
    weights = weights / weights.sum(axis=1, keepdims=True)

    def paired(a, b):
        gap = a - b
        boot = np.einsum('ij,j->i', weights, gap.mean(0))
        return dict(delta_passed=int(gap.sum()), delta_rate=float(gap.mean()),
                    wins=int((gap > 0).sum()), losses=int((gap < 0).sum()),
                    unchanged=int((gap == 0).sum()), by_site=gap.sum(0).tolist(),
                    by_group=gap.tolist(), delta_rate_ci95=np.quantile(boot, [.025, .975]).tolist())

    def score(bits):
        scores = {}
        outcomes = {}
        for mode in ('zero', 'negative_only', 'positive_only', 'negative_first', 'positive_first'):
            c = _choice(bits, mode)
            observed = Y[:, np.arange(n), c]
            outcomes[mode] = observed
            scores[mode] = dict(passed=int(observed.sum()), rate=float(observed.mean()),
                                offsets=[OFFSETS[j] for j in c], by_site=observed.sum(0).tolist(),
                                by_group=observed.tolist(), vs_straight=paired(observed, Y[:, :, 0]))
        return scores, outcomes

    baseline, bh = score(hist)
    candidate, ph = score(pred)
    flips = _curve(hist, totals, r, 'negative_first')
    reverse = _curve(hist, totals, r, 'positive_first')
    wrong = hist != pred
    k = int(wrong.sum())

    def position(curve, mode):
        item = curve[k]
        actual = candidate[mode]['passed']
        frequency = item['count_histogram']
        equal = frequency.get(str(actual), 0)
        if not equal:
            raise ArithmeticError("predicted score missing from exact distribution")
        lower = sum(c for s, c in frequency.items() if int(s) < actual)
        return dict(passed=actual, rate=actual/(n*r),
                    history_passed=baseline[mode]['passed'],
                    changed_sites=sum(a != b for a,b in zip(candidate[mode]['offsets'],
                                                            baseline[mode]['offsets'])),
                    masks_below=lower, masks_equal=equal, masks_above=item['masks']-lower-equal,
                    masks_total=item['masks'], uniform_mean_rate=item['mean_rate'])

    actual = dict(k=k, correct_bits=2*n-k, total_bits=2*n, agreement=1-k/(2*n),
                  incorrect_by_side=wrong.sum(0).tolist(), flipped_bits=wrong.tolist(),
                  passed=candidate['negative_first']['passed'], rate=candidate['negative_first']['rate'],
                  negative_first=position(flips, 'negative_first'),
                  positive_first=position(reverse, 'positive_first'))
    return dict(
        sites=sites, repeats=r, groups=n*r, actions_m=list(OFFSETS), bit_offsets_m=list(OFFSETS[1:]),
        Y=Y.tolist(), station_pass_counts=totals.tolist(),
        history_signs=hist.tolist(), predicted_signs=pred.tolist(),
        history=baseline, predicted=candidate, actual=actual,
        predicted_minus_history={key:paired(ph[key], bh[key]) for key in bh},
        tie_order={name:dict(both_cheaper_sites=int(np.all(bits, axis=1).sum()),
                            positive_minus_negative_first=paired(out['positive_first'],out['negative_first']))
                   for name,bits,out in [('history',hist,bh),('predicted',pred,ph)]},
        flips=flips, flips_positive_first=reverse,
        bootstrap=dict(seed=BOOT_SEED, repetitions=BOOT_REPS, site_prefixes=prefixes,
                       n_prefixes=len(unique), unit="paired prefix clusters with all repeats retained"),
        scope=("Historical energy signs are the Hamming reference. Uniform masks, best and worst "
               "cases are exact conditional diagnostics on these fixed outcomes, not model error "
               "probabilities, safety guarantees or fresh trials. Histogram counts are numbers of "
               "masks, not flights. Intervals are descriptive, not acceptance tests."))


def _selftest():
    sites = ['A_1','A_2','B_1']
    ref = np.array([[1,1],[0,0],[1,0]])
    pred = np.array([[1,0],[0,1],[0,0]])
    Y = np.array([[[1,1,0],[0,1,1],[1,0,0]],
                  [[1,0,0],[1,1,1],[1,1,0]]])
    out = evaluate(sites, ref.astype(bool), pred, Y.astype(bool))
    json.dumps(out, allow_nan=False)
    assert out['actual']['k']==3 and out['actual']['passed']==5
    assert out['history']['zero']['passed']==5
    assert out['history']['negative_first']['passed']==3
    assert out['history']['positive_first']['passed']==2
    assert out['predicted_minus_history']['negative_first']['delta_passed']==2
    for key,order in [('flips', [0,1]), ('flips_positive_first', [1,0])]:
        for k,item in enumerate(out[key]):
            counter=Counter()
            for mask in combinations(range(ref.size),k):
                bits=ref.copy()
                for j in mask:
                    bits.flat[j]=1-bits.flat[j]
                score=0
                for i,row in enumerate(bits):
                    c=next((a+1 for a in order if row[a]),0)
                    score+=int(Y[:,i,c].sum())
                counter[str(score)]+=1
            assert item['count_histogram']==dict(counter)
    rng=np.random.default_rng(7)
    out=evaluate(['S'+str(i) for i in range(19)], rng.integers(0,2,(19,2)),
                 rng.integers(0,2,(19,2)), rng.integers(0,2,(3,19,3)))
    assert sum(z['masks'] for z in out['flips'])==2**38
    assert out['flips'][0]['mean_passed']==out['history']['negative_first']['passed']
    json.dumps(out, allow_nan=False)
    print("PASS: brute-force both orders, all 2^38 masks counted by DP, JSON serialization")


if __name__=='__main__':
    _selftest()

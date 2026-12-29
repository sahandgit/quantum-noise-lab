"""Richardson extrapolation and variance-aware measurement allocation."""
import numpy as np

def richardson(scales):
    x = np.asarray(scales, float)
    if x.ndim != 1 or len(x) < 1 or not np.all(np.isfinite(x)) or np.any(x <= 0) or len(set(x)) != len(x):
        raise ValueError("Noise scales must be unique, finite, positive")
    # Lagrange interpolation at zero: exact cancellation of degree 1..m-1.
    return np.array([np.prod([-v/(u-v) for v in x if v != u]) for u in x])

def allocate(weights, budget, minimum=1):
    """Integer allocation with an exact total and minimum per measurement cell."""
    weights = np.asarray(weights, float)
    if weights.size == 0 or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Invalid weights")
    if minimum < 1 or int(minimum) != minimum or int(budget) != budget or budget < minimum*weights.size:
        raise ValueError("Insufficient integer budget")
    flat=weights.ravel()
    if flat.sum() == 0:
        flat=np.ones_like(flat)
    raw=(budget-minimum*flat.size)*flat/flat.sum()
    out=np.floor(raw).astype(int)+minimum
    rem=budget-out.sum()
    out[np.argsort(-(raw-np.floor(raw)),kind="stable")[:rem]] += 1
    return out.reshape(weights.shape)

def sample_means(true_means, shots, rng, trials=1):
    p=np.clip((np.asarray(true_means)+1)/2,0,1)
    return 2*rng.binomial(np.asarray(shots), p, size=(trials,)+p.shape)/shots-1

def estimate(means, coeff, budget, rng, trials=1000, mode="uniform", pilot_per_cell=32):
    """Estimate under a fixed total shot budget; pilot data never reused in estimate.

    Coeff are combined scale×Pauli coefficients. Pilot allocation is estimated per
    trial, not using inaccessible simulator probabilities; pilot costs are counted.
    """
    means, coeff=np.asarray(means), np.asarray(coeff)
    if means.shape != coeff.shape:
        raise ValueError("Mismatched cell arrays")
    if mode=="uniform":
        n=allocate(np.ones_like(coeff),budget)
        values=sample_means(means,n,rng,trials)
        return values.reshape(trials,-1) @ coeff.ravel()
    if mode=="coefficient":
        n=allocate(abs(coeff),budget)
        values=sample_means(means,n,rng,trials)
        return values.reshape(trials,-1) @ coeff.ravel()
    if mode!="pilot":
        raise ValueError("Unknown allocation mode")
    pilot_total=pilot_per_cell*means.size
    # Jeffreys smoothing prevents a finite pilot with all equal outcomes from
    # assigning effectively zero variance to a non-deterministic observable.
    if pilot_per_cell < 1 or budget < pilot_total+means.size:
        raise ValueError("Insufficient budget for pilot and production")
    counts=rng.binomial(pilot_per_cell,np.clip((means+1)/2,0,1),size=(trials,)+means.shape)
    smooth=(counts+0.5)/(pilot_per_cell+1)
    weights=np.abs(coeff)*np.sqrt(4*smooth*(1-smooth))
    result=np.empty(trials)
    for i in range(trials):
        n=allocate(weights[i],budget-pilot_total)
        production=sample_means(means,n,rng,1)[0]
        result[i]=float(np.sum(coeff*production))
    return result

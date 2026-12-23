"""Joint, sky-level percentile bootstrap for paired D2PS contrasts."""
import numpy as np


def paired_bootstrap(series, statistic, *, n_boot=10_000, seed=42, overlap=False,
                     expected_n=None, confidence=.95):
    """Resample pair IDs once per replicate and recompute statistic(aligned_arrays).

    series[label] maps unique pair_id strings to numbers, vectors or spectra.
    The statistic receives {label: array} with skies on axis 0 and returns a
    scalar or an array. Intervals are pointwise. Use overlap=True deliberately
    for 100-vs-200 comparisons and set expected_n to check completeness.
    """
    if not series or n_boot < 2 or not 0 < confidence < 1:
        raise ValueError("Check inputs, confidence and bootstrap count")
    common = set.intersection(*(set(records) for records in series.values()))
    if not overlap and any(len(r) != len(common) for r in series.values()):
        raise ValueError("Unmatched pair IDs. Select a common cohort or use overlap=True.")
    ids = sorted(common)
    n = len(ids)
    if n < 2 or (expected_n is not None and n != expected_n):
        raise ValueError(f"Unexpected number of common pair IDs: {n}")
    aligned = {k: np.stack([r[i] for i in ids]) for k, r in series.items()}
    if any(not np.isfinite(a).all() for a in aligned.values()):
        raise ValueError("Undefined values in the paired cohort")
    estimate = np.asarray(statistic(aligned), dtype=float)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, *estimate.shape))
    for j in range(n_boot):
        take = rng.integers(n, size=n)
        draws[j] = statistic({label: a[take] for label, a in aligned.items()})
    if not np.isfinite(draws).all() or not np.isfinite(estimate).all():
        raise ValueError("Statistic is undefined for at least one draw")
    alpha = (1-confidence)/2
    low, high = np.quantile(draws, [alpha, 1-alpha], axis=0)
    return dict(estimate=estimate, lower=low, upper=high, se=draws.std(axis=0, ddof=1),
                pair_ids=ids, n=n, excluded={k: len(r)-n for k,r in series.items()})

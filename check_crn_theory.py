"""Exercise the full test roster in memory without PySM or Planck assets."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import argparse

import camb
import healpy as hp
import hydra
import numpy as np
from omegaconf import OmegaConf
from cmbml.analysis.paired_bootstrap import paired_bootstrap
from cmbml.sims.paired import TESTS, TEST_POOL, unit_alm, apply_theory
from cmbml.sims.random_seed_manager import SeedFactory
from cmbml.sims.physics_cmb import make_camb_ps
from cmbml.sims.stage_executors.F_make_cosmo_configs_best_fit import ParamConfigExecutor


def theory(job):
    params, camb_lmax, lmax = job
    r = make_camb_ps(params, camb_lmax, do_lensing=False)
    return r.get_unlensed_scalar_cls(lmax=lmax, CMB_unit="muK", raw_cl=True)[:, 0]


def check(job):
    sim, seed, variable, fixed = job
    cls = {"TestVT": theory(variable), **fixed}
    z = unit_alm(seed, variable[-1])
    q = hp.alm2cl(z)[2:]
    power = {}
    for name, cl in cls.items():
        if np.any(cl[2:] <= 0):
            raise ValueError("Ratio check requires strictly positive TT for ell >= 2")
        power[name] = hp.alm2cl(apply_theory(z, cl))[2:]
        np.testing.assert_allclose(power[name]/cl[2:], q, rtol=1e-12, atol=0)
    residuals = []
    for a,b in combinations(cls, 2):
        ratio = power[a]/power[b]
        expected = cls[a][2:]/cls[b][2:]
        np.testing.assert_allclose(ratio, expected, rtol=1e-12, atol=0)
        residuals.append(np.max(np.abs(ratio/expected-1)))
    # A diagnostic of the coupling, with no trained network involved.
    relative = {s: float(power[s][218]/cls[s][220] - 1) for s in ("TestFP", "TestFW")}
    return sim, len(cls), len(residuals), max(residuals), relative


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    with hydra.initialize(config_path="cmbml/cfg", version_base=None):
        cfg = hydra.compose(config_name="config_sim_multibeam")
    ex = ParamConfigExecutor(cfg)
    vt = ex.splits["TestVT"]
    sim = cfg.model.sim
    lmax = sim.downgrade_lmax
    seeds = SeedFactory(sim.cmb.seed_template_map)
    fixed = {s: theory((OmegaConf.to_container(cfg.splits[s].fixed_params), sim.cmb.ell_max, lmax))
             for s in TESTS[1:]}
    jobs = []
    for i in vt.iter_sims():
        with ex.name_tracker.set_context("sim_num", i):
            idx = ex.name_tracker.sim_name()
            params = ex.get_cosmo_params(vt)
        active = {k:v for k,v in fixed.items() if i < ex.splits[k].n_sims}
        jobs.append((idx, seeds.get_seed(split=TEST_POOL, sim=idx), (params, sim.cmb.ell_max, lmax), active))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(check, jobs))
    count = sum(r[1] for r in results)
    pairs = sum(r[2] for r in results)
    assert count == 1000 and pairs == 2400 and len(results) == 200
    print("CAMB", camb.__version__, "healpy", hp.__version__, "NumPy", np.__version__)
    print("Standard skies", len(results), "TT skies", count, "pairs", pairs, "ell", 2, "to", lmax)
    print("Ratio comparisons", pairs*(lmax-1), "max relative discrepancy", max(r[3] for r in results))
    series = {s: {r[0]: r[4][s] for r in results} for s in ("TestFP","TestFW")}
    def mean_diff(x):
        return np.mean(x["TestFP"]-x["TestFW"])
    boot = paired_bootstrap(series, mean_diff, expected_n=200)
    print("Paired mean difference of fractional power fluctuations at ell=220", boot["estimate"])
    print("Paired bootstrap 95% interval", boot["lower"], boot["upper"])


if __name__ == "__main__":
    main()

"""Common random numbers for full-sky, real-valued scalar temperature simulations."""
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import healpy as hp
import numpy as np
from omegaconf import OmegaConf

from cmbml.core import Split
from cmbml.core.split import Splits
from cmbml.sims.random_seed_manager import SeedFactory

TESTS = ("TestVT", "TestFP", "TestFW", "TestFLeft", "TestFRight", "TestFLow", "TestFHigh")
TEST_POOL = "SharedTest"


def pool_name(name):
    if name in TESTS:
        return TEST_POOL
    if name in ("Train", "Valid"):
        return name
    raise ValueError(f"Unknown multibeam split {name!r}")


def component_splits(splits):
    """Union the requested test intervals, including disjoint resume ranges."""
    result = []
    ranges = []
    for split in splits:
        if not 0 <= split.resume_at <= split.n_sims:
            raise ValueError(f"Invalid resume interval for {split.name}")
        if split.resume_at == split.n_sims:
            continue
        if pool_name(split.name) == TEST_POOL:
            ranges.append((split.resume_at, split.n_sims))
        else:
            result.append(split)
    merged = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    for lo, hi in merged:
        result.append(Split(TEST_POOL, OmegaConf.create(dict(n_sims=hi, resume_at=lo))))
    return Splits(result)


def unit_alm(seed, lmax):
    """E|z_lm|² = 1. Healpy packs nonnegative m in m-major order."""
    rng = np.random.default_rng(seed)
    z = np.empty(hp.Alm.getsize(lmax), dtype=np.complex128)
    z[:lmax+1] = rng.standard_normal(lmax+1)  # m=0 is real
    positive_m = z[lmax+1:]
    positive_m.real = rng.standard_normal(positive_m.size)
    positive_m.imag = rng.standard_normal(positive_m.size)
    positive_m *= np.sqrt(0.5)
    return z


def apply_theory(z, cl):
    """Scale each amplitude by sqrt(C_l), preserving realization power scatter."""
    cl = np.asarray(cl, dtype=float)
    if cl.ndim != 1 or len(cl) < 3 or not np.isfinite(cl).all() or (cl < 0).any():
        raise ValueError("Expected nonnegative finite C_ell")
    if z.shape != (hp.Alm.getsize(len(cl)-1),) or not np.iscomplexobj(z) or not np.isfinite(z).all():
        raise ValueError("Invalid standardized harmonics or inconsistent band limit")
    if np.any(z[:len(cl)].imag):
        raise ValueError("The m=0 modes must be real")
    return hp.almxfl(z, np.sqrt(cl), inplace=False)


def component_ids(split, sim):
    pair = f"{pool_name(split)}/{sim}"
    return dict(pair_id=pair, z_id=f"{pair}/z", fg_id=f"{pair}/fg", noise_id=f"{pair}/noise")


def write_pairing(cfg, splits, namer):
    """One design row per split and index, independent of beam or resume position."""
    dest = Path(cfg.local_system.datasets_root) / cfg.dataset_name / "pairing.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    z_seeds = SeedFactory(cfg.model.sim.cmb.seed_template_map)
    n_seeds = SeedFactory(cfg.model.sim.noise.seed_template)
    with NamedTemporaryFile(mode="w", newline="", dir=dest.parent, delete=False) as f:
        writer = None
        for split in splits:
            pool = pool_name(split.name)
            for i in range(split.n_sims):
                sim = namer.sim_name(i)
                row = dict(split=split.name, sim_index=i, sim=sim, pool=pool,
                           **component_ids(split.name, sim),
                           theory_id=split.name if split.ps_fidu_fixed else f"{split.name}/{sim}",
                           cmb_id=f"{split.name}/{sim}/cmb", lmax=cfg.model.sim.downgrade_lmax,
                           z_seed=z_seeds.get_seed(split=pool, sim=sim))
                for freq in cfg.scenario.detector_freqs:
                    row[f"noise_seed_{freq}"] = n_seeds.get_seed(split=pool, sim=sim, freq=freq)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
    Path(f.name).replace(dest)

"""Choose unlensed theory probes without inspecting a training or test realization."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import camb
import hydra
import numpy as np
import yaml
from omegaconf import open_dict, OmegaConf
from cmbml.sims.physics_cmb import make_camb_ps
from cmbml.sims.stage_executors.F_make_cosmo_configs_best_fit import ParamConfigExecutor


def first_peak(dl):
    i = int(np.argmax(dl[140:311])) + 140
    if i in (140, 310):
        raise ValueError("First peak outside search window")
    left, mid, right = dl[i-1:i+2]
    offset = (left-right) / (2 * (left - 2*mid + right))
    return float(i + offset), float(mid + (right-left)*offset/4)


def evaluate(job):
    params, lmax = job
    result = make_camb_ps(params, lmax=lmax, do_lensing=False)
    dl = result.get_unlensed_scalar_cls(lmax=310, CMB_unit="muK")[:, 0]
    return first_peak(dl)


def choose(peaks):
    # Quantile ranks, paired with a median on the other axis.
    n = len(peaks)
    ranks = (np.argsort(np.argsort(peaks, axis=0), axis=0) + 0.5) / n
    chosen = {}
    for name, point in {"TestFLeft": (.05, .5), "TestFRight": (.95, .5),
                        "TestFLow": (.5, .05), "TestFHigh": (.5, .95)}.items():
        order = np.argsort(np.sum((ranks - point)**2, axis=1))
        chosen[name] = next(int(i) for i in order if i not in chosen.values())
    return chosen, ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("peak_candidates"))
    args = parser.parse_args()
    if args.count < 4:
        parser.error("Need at least four candidates")
    with hydra.initialize(config_path="cmbml/cfg", version_base=None):
        cfg = hydra.compose(config_name="config_sim_multibeam")
    with open_dict(cfg.splits):
        cfg.splits.TestCandidatePool = {"n_sims": args.count}
    sampler = ParamConfigExecutor(cfg)
    split = sampler.splits["TestCandidatePool"]
    lmax = cfg.model.sim.cmb.ell_max
    jobs = []
    for i in split.iter_sims():
        with sampler.name_tracker.set_context("sim_num", i):
            jobs.append((sampler.get_cosmo_params(split), lmax))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        peaks = np.array(list(pool.map(evaluate, jobs)))
    chosen, ranks = choose(peaks)
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "candidates.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "ell_peak", "D_peak_uK2", "ell_rank", "D_rank", *jobs[0][0]])
        for i, (params, _) in enumerate(jobs):
            writer.writerow([i, *peaks[i], *ranks[i], *params.values()])
    print("CAMB", camb.__version__, "lmax", lmax, "candidates", len(jobs))
    for name in ("TestFP", "TestFW"):
        print(name, evaluate((OmegaConf.to_container(cfg.splits[name].fixed_params), lmax)))
    probes = {}
    for name, i in chosen.items():
        print(name, i, peaks[i], ranks[i])
        probes[name] = dict(ps_fidu_fixed=True, n_sims=100,
                            n_sims_cap="${n_infer_cap}", fixed_params=jobs[i][0])
    write_probes(probes, args.output)


def write_probes(probes, output):
    (output / "probes.yaml").write_text(yaml.safe_dump(probes, sort_keys=False))

if __name__ == "__main__":
    main()

"""Change one small-scale seed at a time. Report full-sky Stokes I changes."""
import argparse
import csv
from pathlib import Path

import healpy as hp
import hydra
import numpy as np
import pysm3.units as u
from omegaconf import OmegaConf

from cmbml.sims.stage_executors.multibeam import RenderBeamsExecutor
from cmbml.utils.planck_instrument import make_instrument
from cmbml.utils.pysm_flex_sky import FlexSky


def band_rms(alm, window, low, high):
    ell = np.arange(low, high+1)
    cl = hp.alm2cl(alm)
    return np.sqrt(np.sum((2*ell + 1)*cl[ell]*window[ell]**2)/(4*np.pi))


def project(sky, detector, sim):
    args = (detector.wn, detector.tx) if sim.do_bandpass_int_each_sim else (detector.cen_freq,)
    temp = sky.get_emission(*args)[0].to_value(u.uK_CMB, equivalencies=u.cmb_equivalencies(detector.cen_freq))
    return hp.map2alm(temp, pol=False, lmax=sim.downgrade_lmax, iter=3)


def audit(cfg, component, seeds, writer):
    sim = cfg.model.sim
    instrument = make_instrument(cfg)
    windows = RenderBeamsExecutor(cfg).windows
    names = {"d11": ["template", "beta", "dust_temperature"], "s6": ["template", "beta"]}[component]
    spec = OmegaConf.to_container(sim.fgs[component], resolve=True)
    spec.pop("dist")
    spec["seeds"] = seeds
    sky = FlexSky(nside=sim.nside_sky, component_config={component: spec},
                  output_unit=u.Unit(sim.sky_unit))
    baseline = {f: project(sky, d, sim) for f, d in instrument.dets.items()}
    for idx, name in enumerate(["repeat", *names]):
        new = seeds.copy()
        if idx:
            new[idx-1] += 1
        sky.redraw_component(component, new)
        for f, det in instrument.dets.items():
            diff = project(sky, det, sim) - baseline[f]
            for beam in cfg.beams:
                width, window = windows[beam, f]
                for lo, hi in [(2,430), (431,sim.downgrade_lmax)]:
                    ref = band_rms(baseline[f], window, lo, hi)
                    delta = band_rms(diff, window, lo, hi)
                    writer.writerow([component, name, str(seeds), str(new), f, beam, width, lo, hi,
                                     ref, delta, delta/ref if ref else ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("temperature_seeds.csv"))
    p.add_argument("--component", choices=["d11", "s6", "both"], default="both")
    args = p.parse_args()
    with hydra.initialize(config_path="cmbml/cfg", version_base=None):
        cfg = hydra.compose(config_name="config_sim_multibeam")
    with args.output.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["component", "changed", "baseline_seeds", "new_seeds", "GHz", "beam",
                         "arcmin", "ell_min", "ell_max", "baseline_rms_uK", "delta_rms_uK", "fraction"])
        for component, seeds in [("d11", [8192,777,888]), ("s6", [555,444])]:
            if args.component in ("both", component):
                audit(cfg, component, seeds, writer)
                out.flush()


if __name__ == "__main__":
    main()

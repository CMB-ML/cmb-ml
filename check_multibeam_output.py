"""Independently reconstruct one paired simulation across all saved beam branches."""
import argparse
import csv
from pathlib import Path

import healpy as hp
import numpy as np
from astropy.io import fits


def check(dataset, index=0, beams=("NoneBeam", "Common20p6", "Planck", "CMBML")):
    with (dataset / "pairing.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["sim_index"]) == index]
    if not rows or len({r["split"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate pairing rows")
    work = dataset / "Simulation_Working"
    base = work / "Simulation_D_Alms"
    ps = work / "Simulation_CMB_Power_Spectra"
    count = 0
    worst = 0.
    for row in rows:
        split, sim, pool = row["split"], row["sim"], row["pool"]
        expected_pool = "SharedTest" if split.startswith("Test") else split
        assert pool == expected_pool and row["pair_id"] == f"{pool}/{sim}"
        path = base / pool / sim
        cmb = np.load(base / split / sim / "cmb_alm.npy")
        z = np.load(path / "z_alm.npy")
        L = int(row["lmax"])
        assert z.size == cmb.size == hp.Alm.getsize(L)
        theory = ps / row["theory_id"] / "cmb_ps_fid.txt"
        ell, dl = np.loadtxt(theory, usecols=(0,1), unpack=True)
        np.testing.assert_array_equal(ell[:L+1], np.arange(L+1))
        gain = np.zeros(L+1)
        ls = np.arange(2, L+1)
        gain[2:] = np.sqrt(dl[2:L+1] * 2*np.pi/(ls*(ls+1)))
        modes = hp.Alm.getlm(L)[0]
        np.testing.assert_allclose(cmb, z * gain[modes], rtol=1e-12, atol=1e-12)
        freqs = [int(k.split("_")[-1]) for k in row if k.startswith("noise_seed_")]
        assert freqs
        for branch in beams:
            folder = dataset / f"Simulation_{branch}" / split / sim
            target = hp.read_map(folder / "cmb_map_fid.fits")
            nside = hp.get_nside(target)
            np.testing.assert_allclose(target, hp.alm2map(cmb, nside, pol=False), atol=1e-9, rtol=1e-11)
            for f in freqs:
                fn = folder / f"obs_{f}_map.fits"
                h = fits.getheader(fn, 1)
                assert h["BEAMSET"] == branch and h["PAIRID"] == row["pair_id"]
                assert h["SPLIT"] == split and h["LMAXSKY"] == L and not h["LENSED"]
                assert h["TUNIT1"].strip() == "uK_CMB" and h["ORDERING"].strip() == "RING"
                width = h["FWHMAM"]
                if branch in ("NoneBeam", "Common20p6"):
                    assert width == (0 if branch == "NoneBeam" else 20.6)
                else:
                    assert width > 0
                sigma = np.deg2rad(width/60) / np.sqrt(8*np.log(2))
                window = np.exp(-.5*modes*(modes+1)*sigma**2)
                expected = hp.read_map(work / "Simulation_E_Noise" / pool / sim / f"noise_{f}_map.fits")
                # Add independently synthesized components in pixel space.
                for alm in (cmb, np.load(base/"Fixed"/f"fg_{f}_alm.npy"),
                            np.load(path/f"varied_fg_{f}_alm.npy")):
                    expected += hp.alm2map(alm*window, nside, pol=False)
                error = np.linalg.norm(hp.read_map(fn)-expected)/np.linalg.norm(expected)
                if not error < 1e-10:
                    raise ValueError(f"{fn} relative RMS {error}")
                worst = max(worst, error)
                count += 1
    print(f"Checked {count} channel maps across {len(rows)} splits. Worst relative RMS {worst:.4g}")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    check(args.dataset, args.index)

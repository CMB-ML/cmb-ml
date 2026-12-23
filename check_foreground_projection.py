"""Compare separate foreground caches with one pixel-first projection at production resolution."""
from types import SimpleNamespace

import healpy as hp
import numpy as np
import pysm3.units as u

from cmbml.sims.foreground_projection import project_intensity


def check(nside_sky=2048, nside=512, lmax=1280):
    # Unequal sky patterns and a frequency-dependent amplitude. No external data.
    det = SimpleNamespace(nom_freq=217, cen_freq=217*u.GHz,
                          wn=np.array([200., 217., 231.])*u.GHz, tx=np.array([.2, 1., .25]))
    rng = np.random.default_rng(2204)
    a = rng.normal(2, 5, hp.nside2npix(nside_sky))
    b = rng.normal(1, 4, a.size)
    b *= 1 + .1 * np.tanh(a)
    def fixed(*args):
        assert args[0] is det.wn and args[1] is det.tx
        return u.Quantity(a, u.uK_CMB, copy=False)
    def varied(*args):
        assert len(args) == 1 and args[0] is det.cen_freq
        return u.Quantity(b, u.uK_CMB, copy=False)
    x = project_intensity(SimpleNamespace(get_emission=fixed), det, nside_sky, lmax, integrate=True)
    y = project_intensity(SimpleNamespace(get_emission=varied), det, nside_sky, lmax, integrate=False)
    ref = hp.map2alm(a+b, pol=False, lmax=lmax, iter=3)
    relative = np.linalg.norm(x+y-ref)/np.linalg.norm(ref)
    print(f"NSIDE {nside_sky} -> {nside}, lmax {lmax}, relative alm error {relative:.4g}")
    assert relative < 1e-11
    for width in (0., 20.6, 5., 22.3):
        beam = hp.gauss_beam(np.deg2rad(width/60), lmax=lmax)
        def render(alm):
            return hp.alm2map(hp.almxfl(alm, beam), nside, pol=False)
        target = render(ref)
        error = np.linalg.norm(render(x)+render(y)-target)/np.linalg.norm(target)
        print(f"FWHM {width} arcmin, relative map RMS {error:.4g}")
        assert error < 1e-11


if __name__ == "__main__":
    check()

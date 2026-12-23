"""Frequency-dependent Stokes I at sky resolution, projected once per channel."""
import healpy as hp
import numpy as np
import pysm3.units as u


def project_intensity(sky, detector, nside_sky, lmax, *, integrate):
    """Keep the established CMB-ML effective-frequency calibration for both paths."""
    if integrate:
        emission = sky.get_emission(detector.wn, detector.tx)
    else:
        emission = sky.get_emission(detector.cen_freq)
    # PySM supplies I/Q/U even when the simulation uses I alone.
    intensity = emission[0] if emission.ndim == 2 else emission
    temp = intensity.to_value(u.uK_CMB, equivalencies=u.cmb_equivalencies(detector.cen_freq))
    del intensity, emission
    if (temp.shape != (hp.nside2npix(nside_sky),) or
            not np.isfinite(temp).all() or hp.mask_bad(temp).any()):
        raise ValueError(f"Invalid foreground at {detector.nom_freq} GHz")
    return hp.map2alm(temp, pol=False, lmax=lmax, iter=3)

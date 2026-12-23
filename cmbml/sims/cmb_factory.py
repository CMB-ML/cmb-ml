from pathlib import Path
import logging

import healpy as hp
from pysm3 import CMBLensed, CMBMap
import pysm3.units as u
from pysm3.models.cmb import simulate_tebp_correlated
from omegaconf.errors import ConfigAttributeError
from cmbml.core import Asset

import numpy as np


logger = logging.getLogger(__name__)


class CMBFactory:
    """
    Factory for returning objects with the CMB component.
    Returns a basic CMB map or a lensed CMB map.
    Lensed is default by virtue of 'make_cmb()'.

    Attributes:
        nside (int): The nside for the sky.
        max_nside_pysm_component (int): The maximum nside for the PySM component.
        apply_delens (bool): Whether to apply delensing.
        delensing_ells (str): The delensing ells.
        map_dist (str): The map distribution for the CMB.
    
    Methods:
        make_basic_cmb(seed: int, cmb_ps_fid_path: str) -> CMBMap:
            Returns a basic CMB map.
        make_cmb(seed: int, cmb_ps_fid_path: str) -> CMBLensed:
            Returns a lensed CMB
    """
    def __init__(self, cfg):
        self.nside = cfg.model.sim.nside_sky
        self.max_nside_pysm_component = None
        self.apply_delens = False
        self.delensing_ells = None
        self.map_dist = None
        if cfg.model.sim.cmb.cmb_type == "lensed":
            self.make_cmb = self.make_cmb_lensed
        elif cfg.model.sim.cmb.cmb_type == "basic":
            self.make_cmb = self.make_basic_cmb
        elif cfg.model.sim.cmb.cmb_type == "empty":
            self.make_cmb = self.make_empty_cmb
        else:
            raise ConfigAttributeError("cmb_type", cfg.model.sim.cmb.cmb_type)

    def make_basic_cmb(self, seed, cmb_ps_fid_path) -> CMBMap:
        if not Path(cmb_ps_fid_path).exists():
            raise ValueError(f"Could not find theory spectrum at {cmb_ps_fid_path}")
        return BasicCMB(nside=self.nside,
                        cmb_spectra=cmb_ps_fid_path,
                        cmb_seed=seed,
                        max_nside=self.max_nside_pysm_component,
                        map_dist=self.map_dist)

    def make_empty_cmb(self, seed, cmb_ps_fid_path) -> CMBMap:
        return EmptyCMB(nside=self.nside,
                        cmb_spectra=cmb_ps_fid_path,
                        cmb_seed=seed,
                        max_nside=self.max_nside_pysm_component,
                        map_dist=self.map_dist)


    def make_cmb_lensed(self, seed, cmb_ps_fid_path) -> CMBLensed:
        if not Path(cmb_ps_fid_path).exists():
            raise ValueError(f"Could not find theory spectrum at {cmb_ps_fid_path}")
        return CMBLensed(nside=self.nside,
                         cmb_spectra=cmb_ps_fid_path,
                         cmb_seed=seed,
                         max_nside=self.max_nside_pysm_component,
                         apply_delens=self.apply_delens,
                         delensing_ells=self.delensing_ells,
                         map_dist=self.map_dist)


class EmptyCMB(CMBMap):
    def __init__(
        self,
        nside,
        cmb_spectra,
        max_nside=None,
        cmb_seed=None,
        map_dist=None
        ):
        try:
            super().__init__(nside=nside, max_nside=max_nside, map_dist=map_dist)
        except ValueError:
            pass  # suppress exception about not providing any input map
        self.cmb_spectra = np.zeros((1,1))
        self.cmb_seed = cmb_seed
        self.map = u.Quantity(self.make_cmb(), unit=u.uK_CMB, copy=False)

    def make_cmb(self):
        """Returns arrays of zeros for debugging.

        :return: function -- "CMB" maps.
        """
        cmb = u.Quantity(np.zeros((3, hp.nside2npix(self.nside))), unit=u.uK_CMB, copy=False)
        return cmb


class BasicCMB(CMBMap):
    """
    Basic CMB
    Pulled from PySM3's CMBLensed class, with lensing removed.
    Correctness not guaranteed.
    
    Attributes:
        nside (int): The nside for the sky.
        cmb_spectra (str): The input text file from CAMB, spectra unlensed.
        cmb_seed (int): The numpy random seed for synfast, set to None for a random seed.
        map_dist (str): The map distribution.

    Methods:
        make_cmb() -> np.ndarray:
            Returns correlated CMB (T, Q, U) maps.
    """
    def __init__(
        self,
        nside,
        cmb_spectra,
        max_nside=None,
        cmb_seed=None,
        map_dist=None
        ):
        try:
            super().__init__(nside=nside, max_nside=max_nside, map_dist=map_dist)
        except ValueError:
            pass  # suppress exception about not providing any input map
        self.cmb_spectra = self.read_txt(cmb_spectra, unpack=True)
        self.cmb_seed = cmb_seed
        self.map = u.Quantity(self.make_cmb(), unit=u.uK_CMB, copy=False)

    def make_cmb(self):
        """Returns correlated CMB (T, Q, U) maps.

        :return: function -- CMB maps.
        """
        synlmax = min(3 * self.nside - 1, int(self.cmb_spectra[0, -1]))
        alms = self.draw_alms(self.cmb_spectra, self.cmb_seed, synlmax)
        return np.asarray(hp.alm2map(alms, nside=self.nside, pol=True))

    @staticmethod
    def spectra_to_cls(spectra, lmax, *, temperature_only=False):
        """Convert unpacked CAMB D_ell columns, including or omitting L=0,1."""
        ell = spectra[0]
        if lmax < 2 or ell[0] not in (0, 1, 2) or ell[-1] < lmax or not np.all(np.diff(ell) == 1):
            raise ValueError(f"Expected consecutive CAMB multipoles covering 2..{lmax}")
        use = (ell >= 2) & (ell <= lmax)
        ls = ell[use]
        count = 1 if temperature_only else 4
        cls = np.zeros((count, lmax + 1))
        cls[:, 2:] = spectra[1:count+1, use] * (2 * np.pi / (ls * (ls + 1)))
        if not np.isfinite(cls).all() or np.any(cls[0] < 0):
            raise ValueError("Invalid CAMB spectrum")
        return cls

    @staticmethod
    def draw_alms(spectra, seed, lmax, *, temperature_only=False):
        cls = BasicCMB.spectra_to_cls(spectra, lmax, temperature_only=temperature_only)
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            return hp.synalm(cls[0] if temperature_only else cls, lmax=lmax, new=True)
        finally:
            np.random.set_state(state)

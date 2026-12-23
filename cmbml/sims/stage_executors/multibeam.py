"""Apply the theory once per sky, then render any subset of the beam branches."""
import healpy as hp
import numpy as np
import pysm3.units as u
from omegaconf import DictConfig
from tqdm import tqdm

from cmbml.core import Asset, AssetWithPathAlts, BaseStageExecutor, Split
from cmbml.core.asset_handlers import CambPowerSpectrum, HealpyMap, NpyHandler, QTableHandler
from cmbml.sims.cmb_factory import BasicCMB
from cmbml.sims.paired import (apply_theory, component_ids, component_splits,
                               pool_name, write_pairing)
from cmbml.utils.planck_instrument import unpack_det_table
from .I_make_noise import NoiseMapCreatorExecutor


class PooledNoiseExecutor(NoiseMapCreatorExecutor):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        self.splits = component_splits(self.splits)


class MakeAlmsExecutor(BaseStageExecutor):
    """Apply each split's TT spectrum to the appropriate standardized sky."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg, stage_str="make_alms")

        self.out_cmb: Asset = self.assets_out["cmb_alm"]
        out_cmb_handler: NpyHandler

        self.in_ps: AssetWithPathAlts = self.assets_in["cmb_ps"]
        self.in_z: Asset = self.assets_in["z_alm"]
        in_ps_handler: CambPowerSpectrum
        in_z_handler: NpyHandler

        self.lmax = cfg.model.sim.downgrade_lmax

    def execute(self) -> None:
        self.default_execute()
        write_pairing(self.cfg, self.splits, self.name_tracker)

    def process_split(self, split: Split) -> None:
        pool = pool_name(split.name)
        cl = None
        for i in tqdm(split.iter_sims(), desc=f"CMB {split.name}"):
            with self.name_tracker.set_context("sim_num", i):
                if cl is None or not split.ps_fidu_fixed:
                    path = self.in_ps.resolve_path(use_alt_path=split.ps_fidu_fixed)
                    spectra = np.loadtxt(path, unpack=True, usecols=(0, 1))
                    cl = BasicCMB.spectra_to_cls(spectra, self.lmax, temperature_only=True)[0]
                with self.name_tracker.set_context("split", pool):
                    z = self.in_z.read()
                self.out_cmb.write(data=apply_theory(z, cl))


class RenderBeamsExecutor(BaseStageExecutor):
    """Synthesize B_l (T_lm + F_lm) and then add the same noise for each beam."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg, stage_str="render_beams")

        self.out_obs: Asset = self.assets_out["obs_maps"]
        self.out_cmb: Asset = self.assets_out["cmb_map"]
        out_obs_handler: HealpyMap
        out_cmb_handler: HealpyMap

        self.in_cmb: Asset = self.assets_in["cmb_alm"]
        self.in_fixed: Asset = self.assets_in["fixed_fg_alm"]
        self.in_varied: Asset = self.assets_in["varied_fg_alm"]
        self.in_noise: AssetWithPathAlts = self.assets_in["noise_maps"]
        self.in_planck: Asset = self.assets_in["planck_deltabandpass"]
        self.in_cmbml: Asset = self.assets_in["deltabandpass"]
        in_cmb_handler: NpyHandler
        in_fixed_handler: NpyHandler
        in_varied_handler: NpyHandler
        in_noise_handler: HealpyMap
        in_planck_handler: QTableHandler
        in_cmbml_handler: QTableHandler

        self.fixed = {}
        self.lmax = cfg.model.sim.downgrade_lmax
        self.nside = cfg.scenario.nside
        self.freqs = list(cfg.scenario.detector_freqs)
        self.windows = {}
        tables = {"Planck": self.in_planck, "CMBML": self.in_cmbml}
        if not cfg.beams or len(set(cfg.beams)) != len(cfg.beams):
            raise ValueError("Specify one or more distinct beams")
        for beam in cfg.beams:
            if beam in tables:
                table = unpack_det_table(tables[beam].read())
                widths = {f: float(table[f]["fwhm"].to_value(u.arcmin)) for f in self.freqs}
            elif beam in ("NoneBeam", "Common20p6"):
                widths = dict.fromkeys(self.freqs, 0.0 if beam == "NoneBeam" else 20.6)
            else:
                raise ValueError(f"Unknown beam {beam}")
            for freq, width in widths.items():
                if not np.isfinite(width) or (beam != "NoneBeam" and width <= 0):
                    raise ValueError(f"Invalid FWHM for {beam} at {freq}")
                self.windows[beam, freq] = width, hp.gauss_beam(np.deg2rad(width / 60), lmax=self.lmax)

    def execute(self) -> None:
        self.default_execute()

    def process_split(self, split: Split) -> None:
        for i in tqdm(split.iter_sims(), desc=f"Render {split.name}"):
            with self.name_tracker.set_context("sim_num", i):
                self.process_sim(split)

    def check_alm(self, alm):
        if alm.shape != (hp.Alm.getsize(self.lmax),) or not np.iscomplexobj(alm) or not np.isfinite(alm).all():
            raise ValueError("Invalid cached alm or inconsistent lmax")
        return alm

    def process_sim(self, split: Split) -> None:
        cmb = self.check_alm(self.in_cmb.read())
        target = hp.alm2map(cmb, self.nside, pol=False)
        for beam in self.cfg.beams:
            with self.name_tracker.set_context("beam", beam):
                self.write_map(self.out_cmb, target, "Target", 0.0)
        for freq in self.freqs:
            with self.name_tracker.set_context("freq", freq):
                with self.name_tracker.set_context("split", pool_name(split.name)):
                    if freq not in self.fixed:
                        self.fixed[freq] = self.check_alm(self.in_fixed.read())
                    sky = cmb + self.fixed[freq] + self.check_alm(self.in_varied.read())
                    noise = self.in_noise.read(use_alt_path=False)[0].to_value(u.uK_CMB)
                if noise.shape != target.shape or not np.isfinite(noise).all():
                    raise ValueError(f"Invalid noise at {freq} GHz")
                for beam in self.cfg.beams:
                    width, window = self.windows[beam, freq]
                    signal = hp.alm2map(hp.almxfl(sky, window, inplace=False), self.nside, pol=False)
                    with self.name_tracker.set_context("beam", beam):
                        self.write_map(self.out_obs, signal + noise, beam, width)

    def write_map(self, asset, values, beam, width):
        split = self.name_tracker.context["split"]
        ids = component_ids(split, self.name_tracker.sim_name())
        asset.write(data=values * u.uK_CMB, column_names=["I_STOKES"],
                    extra_header=[("SPLIT", split), ("PAIRID", ids["pair_id"]),
                                  ("ZID", ids["z_id"]), ("FGID", ids["fg_id"]),
                                  ("NOISEID", ids["noise_id"]), ("BEAMSET", beam), ("FWHMAM", width, "Gaussian FWHM in arcmin"),
                                  ("LMAXSKY", self.lmax), ("LENSED", False)])

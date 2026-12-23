"""Bandpass-integrated fixed foregrounds shared by the full dataset."""
import pysm3
import pysm3.units as u
from omegaconf import DictConfig
from tqdm import tqdm

from cmbml.core import Asset, BaseStageExecutor
from cmbml.core.asset_handlers import NpyHandler  # Import for typing hints
from cmbml.sims.foreground_projection import project_intensity
from cmbml.utils.planck_instrument import Instrument, make_instrument


class FixedForegroundAlmsExecutor(BaseStageExecutor):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg, stage_str="fixed_fg_alms")

        self.out_fixed: Asset = self.assets_out["fixed_fg_alm"]
        out_fixed_handler: NpyHandler

        # No split inputs. make_instrument resolves the detector table and RIMO.
        self.instrument: Instrument = make_instrument(cfg=cfg)
        self.sim = cfg.model.sim
        self.presets = list(self.sim.preset_strings)
        if not self.instrument.bandpass_integration:
            raise ValueError("Fixed foregrounds require RIMO bandpasses for CO line emission")
        if not self.presets or not self.sim.use_constant_fg:
            raise ValueError("Select the fixed foreground presets for this pipeline")

    def execute(self) -> None:
        # Defer expensive template loading until after the pipeline preflight.
        sky = pysm3.Sky(nside=self.sim.nside_sky, preset_strings=self.presets,
                        output_unit=u.Unit(self.sim.sky_unit))
        for freq, det in tqdm(self.instrument.dets.items(), desc="Fixed foregrounds"):
            with self.name_tracker.set_context("freq", freq):
                alm = project_intensity(sky, det, self.sim.nside_sky,
                                        self.sim.downgrade_lmax, integrate=True)
                self.out_fixed.write(data=alm)

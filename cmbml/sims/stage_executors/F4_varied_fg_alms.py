"""Draw one multichannel foreground realization per independent index."""
import pysm3.units as u
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from cmbml.core import Asset, AssetWithPathAlts, BaseStageExecutor, Split
from cmbml.core.asset_handlers import Config, NpyHandler  # Import for typing hints
from cmbml.sims.foreground_projection import project_intensity
from cmbml.sims.paired import component_splits
from cmbml.utils.planck_instrument import Instrument, make_instrument
from cmbml.utils.pysm_flex_sky import FlexSky
from .F_make_fg_configs import ForegroundConfigExecutor


class PooledForegroundConfigExecutor(ForegroundConfigExecutor):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        self.splits = component_splits(self.splits)


class VariedForegroundAlmsExecutor(BaseStageExecutor):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg, stage_str="varied_fg_alms")

        self.out_varied: Asset = self.assets_out["varied_fg_alm"]
        out_varied_handler: NpyHandler

        self.in_params: AssetWithPathAlts = self.assets_in["fg_config"]
        in_params_handler: Config

        self.splits = component_splits(self.splits)
        self.sim = cfg.model.sim
        self.instrument: Instrument = make_instrument(cfg=cfg)
        self.integrate = self.sim.do_bandpass_int_each_sim
        if self.integrate and not self.instrument.bandpass_integration:
            raise ValueError("Full bandpass integration requires RIMO")

    def execute(self) -> None:
        components = OmegaConf.to_container(self.sim.fgs, resolve=True)
        for spec in components.values():
            # Draw instructions belong to the config executor, not PySM.
            spec.pop("dist", None)
            for value in spec.values():
                if isinstance(value, dict):
                    value.pop("dist", None)
        self.sky = FlexSky(nside=self.sim.nside_sky, component_config=components,
                           output_unit=u.Unit(self.sim.sky_unit))
        self.default_execute()

    def process_split(self, split: Split) -> None:
        for i in tqdm(split.iter_sims(), desc=f"Varied foregrounds {split.name}"):
            with self.name_tracker.set_context("sim_num", i):
                self.process_sim()

    def process_sim(self) -> None:
        # Redraw once, then evaluate that same sky at every channel.
        for label, params in self.in_params.read(use_alt_path=False).items():
            if "seeds" in params:
                self.sky.redraw_component(label, params["seeds"]["value"])
            else:
                self.sky.update_component(label, params)
        for freq, det in self.instrument.dets.items():
            with self.name_tracker.set_context("freq", freq):
                # FlexSky adds dust and synchrotron before the single transform.
                alm = project_intensity(self.sky, det, self.sim.nside_sky,
                                        self.sim.downgrade_lmax, integrate=self.integrate)
                self.out_varied.write(data=alm)

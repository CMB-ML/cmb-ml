"""Dimensionless unit-variance Gaussian alms independent of cosmology."""
from omegaconf import DictConfig
from tqdm import tqdm

from cmbml.core import Asset, BaseStageExecutor, Split
from cmbml.core.asset_handlers import NpyHandler  # Import for typing hints
from cmbml.sims.paired import component_splits, unit_alm
from cmbml.sims.random_seed_manager import SeedFactory


class StandardizedCMBAlmsExecutor(BaseStageExecutor):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg, stage_str="standardized_cmb_alms")

        self.out_z: Asset = self.assets_out["z_alm"]
        out_z_handler: NpyHandler

        # No input maps or theory spectra. Never normalize the realized power.
        self.splits = component_splits(self.splits)
        self.seeds = SeedFactory(cfg.model.sim.cmb.seed_template_map)
        self.lmax = cfg.model.sim.downgrade_lmax

    def execute(self) -> None:
        self.default_execute()

    def process_split(self, split: Split) -> None:
        for i in tqdm(split.iter_sims(), desc=f"Standardized CMB {split.name}"):
            with self.name_tracker.set_context("sim_num", i):
                seed = self.seeds.get_seed(split=split.name, sim=self.name_tracker.sim_name())
                self.out_z.write(data=unit_alm(seed, self.lmax))

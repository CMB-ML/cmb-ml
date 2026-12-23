from typing import Dict, List
from pathlib import Path
import logging

import numpy as np
from omegaconf import DictConfig, OmegaConf

from cmbml.core.asset_handlers import Config
from cmbml.core import (
    BaseStageExecutor,
    Split,
    Asset,
    AssetWithPathAlts
)
from cmbml.sims.random_seed_manager import SeedFactory


logger = logging.getLogger(__name__)


class ParamConfigExecutor(BaseStageExecutor):
    """
    ConfigExecutor is responsible for generating the configuration files for the simulation.

    Attributes:
        out_split_config (Asset): The output asset for the split configuration.
        out_wmap_config (AssetWithPathAlts): The output asset for the WMAP configuration.
        wmap_param_labels (List[str]): The labels for the WMAP parameters.
        wmap_chain_length (int): The length of the WMAP chains.
        wmap_chains_dir (Path): The directory containing the WMAP chains.
        seed (int): The seed for the WMAP indices.

    Methods:
        execute() -> None:
            Executes the configuration generation process.
        process_split(split: Split, these_idces) -> None:
            Processes the given split with the given WMAP indices.
        n_ps_for_split(split: Split) -> int:
            Determines the number of power spectra for the given split.
        make_chain_idcs_for_each_split(seed: int) -> Dict[str, List[int]]:
            Generates the WMAP chain indices for each split.
        make_cosmo_param_configs(chain_idcs, split) -> None:
            Generates the cosmological parameter configurations for the given chain indices
    """
    def __init__(self, cfg: DictConfig) -> None:
        # The following stage_str must match the pipeline yaml
        super().__init__(cfg, stage_str="make_cosmo_configs")

        self.out_wmap_config: AssetWithPathAlts = self.assets_out['cosmo_config']
        out_wmap_config_handler: Config

        self.seed_template = cfg.model.sim.cmb.seed_template_ps
        self.params = cfg.model.sim.cmb.camb_params

        for param, settings in self.params.items():
            if "dist" in settings and settings["dist"] not in ["normal", "uniform"]:
                raise ValueError("Distribution must be either uniform or normal.")

        self.seed_factory = SeedFactory(self.seed_template)

    def execute(self) -> None:
        logger.debug(f"Running {self.__class__.__name__} execute() method.")
        for split in self.splits:
            with self.name_tracker.set_context("split", split.name):
                self.process_split(split)

    def process_split(self, split: Split) -> None:
        ps_fidu_fixed = split.ps_fidu_fixed

        if ps_fidu_fixed:
            these_params = self.get_cosmo_params(split)
            self.out_wmap_config.write(use_alt_path=True, data=these_params)
            return
        
        for sim in split.iter_sims():
            with self.name_tracker.set_context("sim_num", sim):
                these_params = self.get_cosmo_params(split)
                self.out_wmap_config.write(use_alt_path=False, data=these_params)

    def get_cosmo_params(self, split) -> Dict[str, List[float]]:
        fixed = self.cfg.splits[split.name].get("fixed_params")
        if fixed is not None:
            if not split.ps_fidu_fixed or split.ps_fidu_planck:
                raise ValueError("fixed_params requires a fixed CAMB split")
            return OmegaConf.to_container(fixed, resolve=True)
        if split.ps_fidu_fixed:
            sim_name = "fixed"
        else:
            sim_name = self.name_tracker.sim_name()
        seed = self.seed_factory.get_seed(
            split=split.name,
            sim=sim_name,
        )

        rng = np.random.default_rng(seed)
        param_draws = {}
        for key, values in self.params.items():
            if "value" in values:
                draw = values["value"]
            else:
                sigma_fac = values.get("sigma_fac", 1)
                scale = values["std"] * sigma_fac
                use_dist = use_dist = values.get("dist", "normal")

                if use_dist == "normal":
                    draw = rng.normal(
                        loc=values["mean"], 
                        scale=scale
                    )
                elif use_dist == "uniform":
                    draw = rng.uniform(
                        low=values["mean"] - scale, 
                        high=values["mean"] + scale
                    )
                else:
                    raise ValueError("Unknown distribution to be used")

            if key == "ln1010as":
                param_draws["As"] = np.exp(draw) * 1e-10
            else:
                param_draws[key] = draw
        return param_draws

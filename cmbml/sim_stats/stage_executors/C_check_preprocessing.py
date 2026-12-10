"""Existence-only preflight check for learned map-recovery pipelines."""

import logging

from omegaconf import DictConfig

from cmbml.core import Asset, BaseStageExecutor
from cmbml.core.asset_handlers import Config, NumpyMap  # Import for typing hints


logger = logging.getLogger(__name__)


class CheckPreprocessingExecutor(BaseStageExecutor):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg, stage_str="check_preprocessing")

        # Input assets (the check resolves paths without reading contents).
        self.in_scalar_stats: Asset = self.assets_in["scalar_stats"]
        self.in_cmb_stat: Asset = self.assets_in["cmb_stat"]
        self.in_obs_stat: Asset = self.assets_in["obs_stat"]
        self.in_cmb_map: Asset = self.assets_in["cmb_map"]
        self.in_obs_maps: Asset = self.assets_in["obs_maps"]
        in_scalar_stats_handler: Config
        in_cmb_stat_handler: NumpyMap
        in_obs_stat_handler: NumpyMap
        in_cmb_map_handler: NumpyMap
        in_obs_maps_handler: NumpyMap

        self.scaling = self.get_stage_element("scaling")
        if self.scaling not in (
            None, "none", "meanstdv_global", "minmax_global",
            "meanstdv_local", "minmax_local",
        ):
            raise ValueError(f"Unknown scaling mode: {self.scaling!r}")
        # Only nominal frequencies are needed; do not construct an instrument
        # or read bandpass tables merely to resolve filenames.
        self.freqs = tuple(cfg.scenario.detector_freqs)
        self.ordering = self.get_stage_element("ordering", "data_preprocess")
        self.dtype = self.get_stage_element("dtype", "data_preprocess")
        # BaseStageExecutor resolves inference splits using the standard
        # ConfigHelper mechanism (including prefix matching and split caps).
        required = {
            name.lower(): self._config_help.get_split(name)
            for name in ("Train", "Valid")
        }
        required.update((split.name.lower(), split) for split in self.splits)
        self.required_splits = tuple(required.values())

    def execute(self) -> None:
        missing_count = 0
        missing_examples = []

        def check(asset):
            nonlocal missing_count
            path = asset.path
            if path.is_file():
                return True
            missing_count += 1
            if len(missing_examples) < 5:
                missing_examples.append(path)
            return False

        # The configuration selects exactly the statistics needed by the
        # normalization procedure. Never open or parse the files.
        before = missing_count
        if self.scaling in ("meanstdv_global", "minmax_global"):
            check(self.in_scalar_stats)
        elif self.scaling in ("meanstdv_local", "minmax_local"):
            check(self.in_cmb_stat)
            for freq in self.freqs:
                with self.name_tracker.set_context("freq", freq):
                    check(self.in_obs_stat)
        if self.scaling in (None, "none"):
            logger.info("No normalization statistics required.")
        elif missing_count == before:
            logger.info("Found statistics for %s.", self.scaling)
        else:
            logger.error("Missing statistics for %s: %d file(s).",
                         self.scaling, missing_count - before)

        logger.info("Preprocessed maps (%s, %s):", self.ordering, self.dtype)
        for split in self.required_splits:
            complete = 0
            before = missing_count
            with self.name_tracker.set_context("split", split.name):
                # The model datasets index from zero up to split.n_sims.
                # resume_at is a simulation-generation control, not a
                # reason to skip prerequisites for model training/inference.
                for sim in range(split.n_sims):
                    with self.name_tracker.set_context("sim_num", sim):
                        found = check(self.in_cmb_map)
                        for freq in self.freqs:
                            with self.name_tracker.set_context("freq", freq):
                                if not check(self.in_obs_maps):
                                    found = False
                        complete += int(found)
            logger.info("  %s: %d/%d simulations (%d missing files)",
                        split.name, complete, split.n_sims,
                        missing_count - before)

        if missing_count:
            examples = "\n".join(str(path) for path in missing_examples)
            raise FileNotFoundError(
                f"Preprocessing check failed: {missing_count} required "
                f"file(s) missing. First {len(missing_examples)} missing path(s):\n"
                f"{examples}"
            )
        logger.info("Preprocessing check passed.")

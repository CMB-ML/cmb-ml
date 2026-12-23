"""Opt-in temperature simulation pipeline. The original entry point is unchanged."""
import hydra
from cmbml.core import PipelineContext, LogMaker
from cmbml.sims.stage_executors.B_make_noise_cache import NoiseCacheExecutor
from cmbml.sims.stage_executors.E2_download_noise_model import DownloadNoiseModelExecutor
from cmbml.sims.stage_executors.F_make_cosmo_configs_best_fit import ParamConfigExecutor
from cmbml.sims.stage_executors.F3_fixed_fg_alms import FixedForegroundAlmsExecutor
from cmbml.sims.stage_executors.F4_varied_fg_alms import (
    PooledForegroundConfigExecutor, VariedForegroundAlmsExecutor,
)
from cmbml.sims.stage_executors.G2_standardized_cmb_alms import StandardizedCMBAlmsExecutor
from cmbml.sims.stage_executors.G_make_power_spectra import TheoryPSExecutor
from cmbml.sims.paired import TESTS, pool_name
from cmbml.sims.stage_executors.multibeam import (
    MakeAlmsExecutor,
    PooledNoiseExecutor, RenderBeamsExecutor,
)


def build_pipeline(cfg, log=None):
    sim = cfg.model.sim
    if cfg.scenario.map_fields != "I" or cfg.scenario.units != "uK_CMB" or cfg.scenario.cmb_beam != 0:
        raise ValueError("Requires intensity in uK_CMB with an unsmoothed target")
    if sim.cmb.cmb_type != "basic" or sim.cmb.do_lensing or sim.cmb.use_chains:
        raise ValueError("Requires unlensed basic CAMB simulations without chains")
    if sim.noise.do_beam_filter or not sim.noise.save_noise:
        raise ValueError("Use shared unfiltered noise")
    if not 2 <= sim.downgrade_lmax <= min(sim.cmb.ell_max, 3*cfg.scenario.nside-1, 3*sim.nside_sky-1):
        raise ValueError("Check CAMB, sky and output band limits")
    for name in cfg.splits:
        if name.lower().startswith(("train", "valid", "test")):
            pool_name(name)
            s = cfg.splits[name]
            if s.get("fgs_fixed") or s.get("noise_fixed"):
                raise ValueError("One random realization is required per index")
            if name in TESTS and bool(s.get("ps_fidu_fixed")) != (name != "TestVT"):
                raise ValueError(f"Incorrect theory mode for {name}")
            if s.get("ps_fidu_planck") or bool(s.get("fixed_params")) != bool(s.get("ps_fidu_fixed")):
                raise ValueError(f"{name} needs explicit fixed_params iff ps_fidu_fixed is true")
    pipeline = PipelineContext(cfg, log)
    groups = {
        "theory": [ParamConfigExecutor, TheoryPSExecutor],
        "noise_setup": [NoiseCacheExecutor, DownloadNoiseModelExecutor],
        "noise": [PooledNoiseExecutor],
        "fg_configs": [PooledForegroundConfigExecutor],
        "fixed_fg": [FixedForegroundAlmsExecutor],
        "varied_fg": [VariedForegroundAlmsExecutor],
        "standardized_cmb": [StandardizedCMBAlmsExecutor],
        "alms": [MakeAlmsExecutor],
        "render": [RenderBeamsExecutor],
    }
    for group, executors in groups.items():
        if cfg.stages[group]:
            for executor in executors:
                pipeline.add_pipe(executor)
    if not pipeline.pipeline:
        raise ValueError("Select at least one stage")
    return pipeline


@hydra.main(version_base=None, config_path="cmbml/cfg", config_name="config_sim_multibeam")
def run(cfg):
    log = LogMaker(cfg)
    log.log_procedure_to_hydra(source_script=__file__)
    pipeline = build_pipeline(cfg, log)
    try:
        pipeline.prerun_pipeline()
        pipeline.run_pipeline()
    finally:
        log.copy_hydra_run_to_dataset_log()


if __name__ == "__main__":
    run()

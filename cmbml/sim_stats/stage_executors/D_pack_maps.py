"""Optional common preprocessing stage for pixel-major temperature maps."""
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple
import logging

import numpy as np
from omegaconf import DictConfig
from tqdm import tqdm

from cmbml.core import Asset, BaseStageExecutor, GenericHandler
from cmbml.core.asset_handlers import Config, HealpyMap, NumpyMap
from cmbml.sim_stats.stage_executors.B_preprocess import FrozenAsset
from cmbml.sim_stats.packed_maps import pack_map_files


logger = logging.getLogger(__name__)


class PackTask(NamedTuple):
    sources: tuple[FrozenAsset, ...]
    destination: Path
    handler: GenericHandler
    nside: int
    dtype: str
    units: str


def pack_task(task: PackTask):
    values = pack_map_files(task.sources, nside=task.nside, dtype=task.dtype, units=task.units)
    task.handler.write(path=task.destination, data=values)


class PackMapsExecutor(BaseStageExecutor):
    """Read raw FITS maps directly; independent of other preprocessing stages."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg, stage_str='data_pack')
        self.in_cmb_map: Asset = self.assets_in['cmb_map']
        in_cmb_map_handler: HealpyMap
        self.in_obs_maps: Asset = self.assets_in['obs_maps']
        in_obs_maps_handler: HealpyMap
        self.out_packed_map: Asset = self.assets_out['packed_map']
        out_packed_map_handler: NumpyMap
        self.out_config: Asset = self.assets_out['pack_config']
        out_config_handler: Config

        self.nside = int(cfg.scenario.nside)
        self.freqs = tuple(int(f) for f in cfg.scenario.detector_freqs)
        self.units = cfg.scenario.units
        self.dtype = np.dtype(self.get_stage_element('dtype')).newbyteorder('=')
        self.num_processes = int(self.get_stage_element('num_processes'))
        if self.map_fields != 'I':
            raise ValueError('Packing supports temperature-only maps.')
        if self.dtype not in (np.dtype('float32'), np.dtype('float64')):
            raise ValueError('Packing requires float32 or float64 maps.')
        if not self.freqs or len(set(self.freqs)) != len(self.freqs) or self.num_processes < 1:
            raise ValueError('Require distinct frequencies and a positive process count.')

    def execute(self) -> None:
        self.ensure_splits()
        expected = dict(nside=self.nside, map_fields='I', units=self.units,
                        ordering='NESTED', dtype=self.dtype.name, normalization=None)
        tasks = []
        splits = {}
        for split in self.splits:
            # Require complete selected splits, not simulation-generation resume offsets.
            splits[split.name] = list(range(split.n_sims))
            for sim in splits[split.name]:
                with self.name_tracker.set_contexts(contexts_dict=dict(split=split.name, sim_num=sim)):
                    paths = []
                    for freq in self.freqs:
                        with self.name_tracker.set_context('freq', freq):
                            paths.append(FrozenAsset(self.in_obs_maps.path, self.in_obs_maps.handler))
                    paths.append(FrozenAsset(self.in_cmb_map.path, self.in_cmb_map.handler))
                    tasks.append(PackTask(tuple(paths), self.out_packed_map.path,
                                          self.out_packed_map.handler, self.nside,
                                          self.dtype.name, self.units))
        if not tasks:
            raise ValueError('No maps selected for packing.')
        # Check all paths before writing any data. Preserve the source arrays.
        if self.out_config.path.exists():
            raise FileExistsError(self.out_config.path)
        for task in tasks:
            if task.destination.exists():
                raise FileExistsError(task.destination)
            for source in task.sources:
                if not source.path.is_file():
                    raise FileNotFoundError(source.path)

        logger.info('Packing %d simulations with %d workers.', len(tasks), self.num_processes)
        pack_task(tasks[0])
        if self.num_processes == 1:
            for task in tqdm(tasks[1:]):
                pack_task(task)
        else:
            with Pool(processes=self.num_processes) as pool:
                for _ in tqdm(pool.imap_unordered(pack_task, tasks[1:]), total=len(tasks)-1):
                    pass
        # Completion/provenance marker, written only after all tasks succeed.
        self.out_config.write(data=dict(
            schema_version=1, dataset=self.name_tracker.dataset_name,
            **expected, byte_order='native', layout='pixel_major_packed',
            detectors=list(self.freqs), columns=[f'obs_{f}' for f in self.freqs]+['cmb'],
            include_cmb=True, splits=splits, source_stage='make_sims'))
        logger.info('Packed map preprocessing completed.')

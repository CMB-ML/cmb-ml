"""Exercise raw FITS packing, units, ordering, and invalid-pixel rejection."""
from pathlib import Path
from tempfile import TemporaryDirectory

import healpy as hp
import numpy as np

from cmbml.core.asset_handlers import HealpyMap, NumpyMap
from cmbml.sim_stats.stage_executors.B_preprocess import FrozenAsset, preprocess_map
from cmbml.sim_stats.stage_executors.D_pack_maps import PackTask, pack_task


def main():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        nside = 4
        npix = hp.nside2npix(nside)
        sources, expected = [], []
        handler = HealpyMap()
        for i in range(5):
            ring = np.arange(npix, dtype=np.float64) + i * 1000
            path = root / f'{i}.fits'
            # Exercise both possible raw FITS orderings and a unit conversion.
            nest = bool(i % 2)
            values = hp.reorder(ring, r2n=True) if nest else ring
            hp.write_map(path, values, nest=nest, dtype=np.float64,
                         column_units=['K_CMB'])
            sources.append(FrozenAsset(path, handler))
            expected.append(hp.reorder((ring * 1e6).astype(np.float32), r2n=True))
        output = root / 'packed_map.npy'
        task = PackTask(tuple(sources), output, NumpyMap(), nside, 'float32', 'uK_CMB')
        pack_task(task)
        packed = np.load(output, allow_pickle=False)
        assert packed.shape == (npix, 5) and packed.flags.c_contiguous
        assert packed.dtype == np.float32
        for i, source in enumerate(sources):
            assert np.array_equal(packed[:, i], expected[i])
            assert np.array_equal(packed[:, i], preprocess_map(
                source.handler.read(source.path), np.float32, 'NESTED', 'uK_CMB', nside))
        invalid = np.zeros(npix)
        invalid[0] = hp.UNSEEN
        hp.write_map(sources[-1].path, invalid, dtype=np.float64,
                     column_units=['uK_CMB'], overwrite=True)
        try:
            pack_task(task._replace(destination=root / 'invalid.npy'))
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid pixel accepted')
        assert not (root / 'invalid.npy').exists()
    print('PASS: direct FITS packing, RING/NESTED, units, dtype, column order, invalid pixels')


if __name__ == '__main__':
    main()

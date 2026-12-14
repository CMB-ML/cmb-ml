"""Pack physical temperature FITS maps into contiguous NESTED pixel rows."""
import numpy as np

from cmbml.sim_stats.stage_executors.B_preprocess import preprocess_map


def pack_map_files(sources, *, nside, dtype, units):
    """Read raw FITS assets in column order using the common map conversion."""
    dtype = np.dtype(dtype).newbyteorder('=')
    sources = tuple(sources)
    if not sources:
        raise ValueError('At least one input map is required.')
    packed = np.empty((12 * nside**2, len(sources)), dtype=dtype)
    for column, source in enumerate(sources):
        # HealpyMap.read returns RING ordering even for NESTED FITS files.
        data = source.handler.read(source.path)
        packed[:, column] = preprocess_map(
            map_data=data, dtype=dtype, ordering='NESTED', units=units, nside=nside)
    return packed

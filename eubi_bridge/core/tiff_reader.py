"""
Readers for TIFF and OME-TIFF files.

Supports both native tifffile-based reading and bioio-tifffile-based reading
for metadata-rich TIFF files.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from typing import Any, Optional

import numpy as np
import zarr

from eubi_bridge.core.reader_interface import ImageReader
from eubi_bridge.utils.logging_config import get_logger
from dyna_zarr import DynamicArray, from_array

if TYPE_CHECKING:
    import dask.array as da

logger = get_logger(__name__)


readable_formats = ('.ome.tiff', '.ome.tif', '.czi', '.lif',
                    '.nd2', '.tif', '.tiff', '.lsm',
                    '.png', '.jpg', '.jpeg')


class TIFFDynaZarrReader(ImageReader):
    """
    High-performance TIFF reader using dyna_zarr library.
    
    Wraps tifffile's zarr interface in a DynamicArray with automatic
    dimension normalization to TCZYX format.
    
    Key features:
    - Returns DynamicArray via get_image_dask_data() (name kept for compatibility)
    - Automatically expands and transposes dimensions to TCZYX
    - Lazy operations - dimension transforms applied without loading data
    - High-performance parallel I/O when writing
    """
    
    def __init__(self, path: str, tiff_file: Any, **kwargs):
        """
        Initialize TIFF reader with dyna_zarr backend.
        
        Parameters
        ----------
        path : str
            Path to the TIFF file.
        tiff_file : tifffile.TiffFile
            Opened TiffFile object.
        **kwargs
            Additional keyword arguments.
        """
        self._path = path
        self.tiff_file = tiff_file
        self.series = 0
        self._set_series_path()
        
        # Set initial scene to populate data
        if self.n_scenes > 0:
            self.set_scene(0)
    
    @property
    def path(self) -> str:
        """Path to the TIFF file."""
        return self._path
    
    @property
    def series_path(self) -> str:
        """Current series identifier."""
        return self._series_path
    
    @property
    def n_scenes(self) -> int:
        """Number of series in the TIFF file."""
        return len(self.tiff_file.series)
    
    @property
    def n_tiles(self) -> int:
        """TIFF doesn't support tiles."""
        return 1
    
    def _set_series_path(self) -> None:
        """Update series path."""
        self._series_path = self._path + f'_{self.series}'
    
    def set_scene(self, scene_index: int) -> None:
        """
        Set the current series and prepare normalized TCZYX array.
        
        This method:
        1. Reads the TIFF series as zarr array
        2. Determines dimension order from TIFF metadata
        3. Constructs DynamicArray wrapper
        4. Applies lazy expand_dims and transpose to normalize to TCZYX
        
        Parameters
        ----------
        scene_index : int
            Index of the scene to select (0-based).
            
        Raises
        ------
        IndexError
            If scene_index is out of range.
        """
        if scene_index < 0 or scene_index >= self.n_scenes:
            raise IndexError(f"Scene index {scene_index} out of range [0, {self.n_scenes})")
        
        # Import dyna_zarr operations
        from dyna_zarr import DynamicArray, from_array
        from dyna_zarr import operations
        
        self.series = scene_index
        self.tiff_file_series = self.tiff_file.series[scene_index]
        self._set_series_path()
        
        # Get zarr array via tifffile's aszarr (existing functionality)
        tiffzarrstore = self.tiff_file_series.aszarr()
        zarr_array = zarr.open(tiffzarrstore, mode='r')
        
        # Wrap in DynamicArray
        dyna_array = DynamicArray(zarr_array)
        
        # Get dimension information from TIFF series
        # tiff_file_series.axes contains dimension order (e.g., 'YX', 'ZYX', 'TZYX', etc.)
        tiff_axes = self.tiff_file_series.axes.upper()
        logger.debug(f"TIFF axes for series {scene_index}: {tiff_axes}")        
        #print(f"[set_scene] Initial TIFF axes: {tiff_axes}, shape: {dyna_array.shape}")
        
        # Preprocess axes to handle 'S' dimension (sample → channel)
        processed_axes, processed_shape = self._preprocess_tiff_axes(tiff_axes, dyna_array.shape)
        #print(f"[set_scene] After preprocess: axes={processed_axes}, shape={processed_shape}")
        
        # If shape changed, some axes were dropped — build drop slices generically.
        # Strategy: walk tiff_axes and processed_axes in parallel; any original
        # axis whose character (or its remap target) is no longer present in the
        # remaining processed_axes is considered dropped and sliced with 0.
        if processed_shape != dyna_array.shape:
            remaining = list(processed_axes)
            slices = []
            for ax in tiff_axes:
                remap_target = self._AXIS_REMAP.get(ax, ax) or ax
                if ax in remaining:
                    remaining.remove(ax)
                    slices.append(slice(None))
                elif remap_target in remaining:
                    remaining.remove(remap_target)
                    slices.append(slice(None))
                else:
                    slices.append(0)          # this axis was dropped
            dyna_array = dyna_array[tuple(slices)]
            logger.debug(f"Dropped axes, new shape: {dyna_array.shape}")
            #print(f"[set_scene] After slicing: shape={dyna_array.shape}")
        
        # Normalize to TCZYX using lazy operations
        #print(f"[set_scene] Calling _normalize_to_tczyx with axes={processed_axes}, array shape={dyna_array.shape}")
        if 'S' in processed_axes:
            # Channels *and* samples: normalise to TCZYXS, then every sample
            # becomes a channel (C x S), read lazily by rectangle.
            from eubi_bridge.core.sample_channels import SamplesAsChannels
            dyna_array = self._normalize_to_tczyx(dyna_array, processed_axes, 'TCZYXS')
            self._sample_layout = (dyna_array.shape[1], dyna_array.shape[5])
            dyna_array = from_array(SamplesAsChannels(dyna_array))
        else:
            self._sample_layout = None
            dyna_array = self._normalize_to_tczyx(dyna_array, processed_axes)
        #print(f"[set_scene] After normalize_to_tczyx: shape={dyna_array.shape}")
        
        # Store the normalized array
        self._dyna_array = dyna_array
        
        # Create mock dims object for compatibility (if needed by downstream code)
        class MockDims:
            """Temporary dims container for compatibility."""
            def __init__(self, shape_dict):
                self.name = 'MockDims'
                for axis, size in shape_dict.items():
                    setattr(self, axis, size)
        
        # Build shape dict from normalized TCZYX
        shape_dict = {
            'T': self._dyna_array.shape[0],
            'C': self._dyna_array.shape[1],
            'Z': self._dyna_array.shape[2],
            'Y': self._dyna_array.shape[3],
            'X': self._dyna_array.shape[4],
        }
        
        self.img = type('MockImg', (), {'dims': MockDims(shape_dict)})()
    
    # Axes that tifffile may emit which are not part of the TCZYX target set.
    # Each entry maps the foreign axis letter to the preferred TCZYX replacement,
    # or None to squeeze it out when size == 1 (and error when size > 1).
    _AXIS_REMAP = {
        'S': None,   # handled separately below (S→C or drop)
        'Q': 'Z',    # tifffile "unknown/sequence" — treat as depth
        'I': 'Z',    # "sequence index" — treat as depth
        'H': 'Z',    # "histogram" sometimes used for z
        'A': 'T',    # "angle" — map to time as best guess
        'V': 'T',    # "view" — map to time as best guess
        'R': 'T',    # "rotation" — map to time as best guess
    }

    def _preprocess_tiff_axes(self, tiff_axes: str, array_shape: tuple) -> tuple:
        """
        Normalise TIFF axes to the TCZYX alphabet.

        Handles:
        - 'S' (sample): replaced by 'C' when no C present, dropped when C present
        - Any other unrecognised axis (Q, I, H, A, V, R …): remapped according
          to ``_AXIS_REMAP``, or squeezed out if size == 1
        - Multiple unknown axes that would map to the same target are resolved
          by keeping the first and squeezing the rest (if size == 1)
        """
        _TARGET = set('TCZYX')

        processed_axes  = tiff_axes
        processed_shape = tuple(array_shape)

        # ── 1. Handle 'S' (sample / interleaved channels) ────────────────────
        if 'S' in processed_axes:
            has_c = 'C' in processed_axes
            s_idx = processed_axes.index('S')
            if has_c and processed_shape[s_idx] > 1:
                # Real channels *and* samples (e.g. RGB per channel): keep S;
                # set_scene folds the samples into channels, C x S of them
                # (sample_channels).  It used to be dropped: sample 0 only.
                logger.debug(f"Found both 'C' and 'S' in '{processed_axes}': "
                             "samples become channels")
            elif has_c:
                # A singleton S next to C holds nothing: drop it
                processed_shape = tuple(v for i, v in enumerate(processed_shape) if i != s_idx)
                processed_axes  = processed_axes.replace('S', '')
            else:
                # S is the only channel-like axis — promote to C
                logger.debug(f"Treating 'S' as 'C' in '{processed_axes}'")
                processed_axes = processed_axes.replace('S', 'C')

        # ── 2. Remap / squeeze any remaining unrecognised axes ────────────────
        unknown = [ax for ax in processed_axes if ax not in _TARGET and ax != 'S']
        for ax in unknown:
            ax_idx    = processed_axes.index(ax)
            ax_size   = processed_shape[ax_idx]
            mapped_to = self._AXIS_REMAP.get(ax, 'Z')   # default unknown → Z

            if mapped_to and mapped_to not in processed_axes:
                # Remap to the target axis
                logger.debug(
                    f"Remapping unknown axis '{ax}' (size {ax_size}) "
                    f"→ '{mapped_to}' in '{processed_axes}'"
                )
                processed_axes = processed_axes.replace(ax, mapped_to, 1)
            elif ax_size == 1:
                # Squeeze singleton unknown axis
                logger.debug(
                    f"Squeezing singleton unknown axis '{ax}' from '{processed_axes}'"
                )
                processed_shape = tuple(v for i, v in enumerate(processed_shape) if i != ax_idx)
                processed_axes  = processed_axes[:ax_idx] + processed_axes[ax_idx + 1:]
            else:
                # Non-singleton axis that can't be cleanly mapped — remap to Z
                # (best-effort; may still be wrong, but avoids a hard crash)
                logger.warning(
                    f"Unknown axis '{ax}' (size {ax_size}) has no clean mapping; "
                    f"treating as 'Z'. Original axes: '{tiff_axes}'"
                )
                processed_axes = processed_axes.replace(ax, 'Z', 1)

        logger.debug(
            f"_preprocess_tiff_axes: '{tiff_axes}' {array_shape} "
            f"→ '{processed_axes}' {processed_shape}"
        )
        return processed_axes, processed_shape
    
    def _normalize_to_tczyx(self, dyna_array: 'DynamicArray', tiff_axes: str,
                            target_axes: str = 'TCZYX') -> 'DynamicArray':
        """
        Normalize array dimensions to TCZYX format using lazy operations.
        
        This method uses dyna_zarr's operations.expand_dims() and operations.transpose()
        to transform arrays from their native TIFF dimension order to the standard
        TCZYX format expected by the rest of the pipeline.
        
        All operations are lazy - no data is loaded during this process.
        
        Parameters
        ----------
        dyna_array : DynamicArray
            Input array with native TIFF dimensions
        tiff_axes : str
            Dimension order string from TIFF metadata (e.g., 'YX', 'CZYX', 'TZCYX')
            
        Returns
        -------
        DynamicArray
            Array with dimensions normalized to TCZYX order
            
        Examples
        --------
        Input: 'YX' (2D) → expand to 'TCZYX' (add T, C, Z as singleton dimensions)
        Input: 'ZYX' (3D) → expand to 'TCZYX' (add T, C as singleton dimensions)
        Input: 'CZYX' → expand to 'TCZYX' (add T as singleton dimension)
        Input: 'TZYX' → expand to 'TCZYX' (add C as singleton dimension)
        Input: 'TZCYX' → transpose to 'TCZYX'
        """
        from dyna_zarr import operations
        
        current_axes = tiff_axes

        #print(f"[_normalize_to_tczyx] Starting with axes={current_axes}, shape={dyna_array.shape}")
        
        # Step 1: Add missing dimensions using expand_dims
        # Build list of dimensions to add with their target positions
        dims_to_add = []
        for target_dim in target_axes:
            if target_dim not in current_axes:
                target_pos = target_axes.index(target_dim)
                dims_to_add.append((target_dim, target_pos))
        
        #print(f"[_normalize_to_tczyx] Dimensions to add: {dims_to_add}")
        
        # Sort by position (reverse order) to maintain correct indices during insertion
        dims_to_add.sort(key=lambda x: x[1], reverse=True)
        
        # Expand dimensions one at a time, updating axes string
        for target_dim, target_pos in dims_to_add:
            # Calculate where to insert in current_axes based on target position
            # We need to find the correct insertion point in the current order
            insert_pos = 0
            for i, ax in enumerate(target_axes[:target_pos]):
                if ax in current_axes:
                    insert_pos = current_axes.index(ax) + 1
            
            #print(f"[_normalize_to_tczyx] Expanding {target_dim} at position {insert_pos}")
            # Expand at the calculated position
            dyna_array = operations.expand_dims(dyna_array, axis=insert_pos)
            #print(f"[_normalize_to_tczyx] After expanding {target_dim}: shape={dyna_array.shape}")
            
            # Update current_axes to reflect the new dimension
            current_axes = current_axes[:insert_pos] + target_dim + current_axes[insert_pos:]
            
            logger.debug(f"Expanded dimension {target_dim} at position {insert_pos}, new axes: {current_axes}")
        
        # Step 2: Transpose to TCZYX if needed
        if current_axes != target_axes:
            # Build permutation map
            perm = tuple(current_axes.index(dim) for dim in target_axes)
            #print(f"[_normalize_to_tczyx] Transposing from {current_axes} to {target_axes}, perm={perm}")
            dyna_array = operations.transpose(dyna_array, perm)
            #print(f"[_normalize_to_tczyx] After transpose: shape={dyna_array.shape}")
            
            logger.debug(f"Transposed from {current_axes} to {target_axes} using permutation {perm}")
            current_axes = target_axes
        
        #print(f"[_normalize_to_tczyx] Final shape: {dyna_array.shape}, axes: {current_axes}")
        
        # Verify the final shape has one dimension per target axis
        if len(dyna_array.shape) != len(target_axes):
            raise RuntimeError(
                f"Dimension normalization failed: expected {len(target_axes)} dimensions "
                f"({target_axes}), got {len(dyna_array.shape)} with axes {current_axes}"
            )
        
        logger.debug(f"Final normalized shape (TCZYX): {dyna_array.shape}")
        return dyna_array
    
    def set_tile(self, tile_index: int) -> None:
        """No-op for TIFF (no tile support)."""
        if tile_index != 0:
            logger.warning("TIFF does not support tiles. Ignoring set_tile().")

    @property
    def sample_layout(self):
        """``(channels, samples)`` when a series has real channels *and*
        samples, which set_scene folded into C x S channels; else None."""
        return getattr(self, '_sample_layout', None)

    def get_image_dask_data(self, **kwargs) -> 'DynamicArray':
        """
        Get image data as DynamicArray (NOT dask array, despite the name).
        
        This method name is kept for compatibility with the ImageReader interface.
        Downstream code expects this method, so we preserve the name even though
        it returns a DynamicArray instead of a dask array.
        
        The DynamicArray provides:
        - Lazy operations (no data loaded until write)
        - Array-like interface (shape, dtype, slicing)
        - High-performance parallel I/O when passed to dyna_zarr writer
        - Dimension normalization to TCZYX already applied
        
        Returns
        -------
        DynamicArray
            Array with TCZYX dimension order, ready for writing.
            
        Raises
        ------
        RuntimeError
            If series has not been set (call set_scene first).
        """
        if not hasattr(self, '_dyna_array'):
            raise RuntimeError(
                "Array not initialized. Call set_scene() before get_image_dask_data()"
            )
        
        return self._dyna_array


class TIFFBioIOReader(ImageReader):
    """
    Reader for TIFF files using bioio-tifffile.
    
    Provides better metadata extraction via bioio but may be slower than
    native tifffile reading.
    """
    
    def __init__(self, path: str, img: Any, **kwargs):
        """
        Initialize TIFF BioIO reader.
        
        Parameters
        ----------
        path : str
            Path to the TIFF file.
        img : bioio Reader
            Initialized bioio TIFF reader.
        """
        self._path = path
        self.img = img
        self.series = 0
        self._set_series_path()
    
    @property
    def path(self) -> str:
        """Path to the TIFF file."""
        return self._path
    
    @property
    def series_path(self) -> str:
        """Current series identifier."""
        return self._series_path
    
    @property
    def n_scenes(self) -> int:
        """Number of scenes."""
        return len(self.img.scenes)
    
    @property
    def n_tiles(self) -> int:
        """TIFF doesn't support tiles."""
        return 1
    
    def _set_series_path(self) -> None:
        """Update series path."""
        self._series_path = self._path + f'_{self.series}'
    
    def set_scene(self, scene_index: int) -> None:
        """Set the current series."""
        if scene_index < 0 or scene_index >= self.n_scenes:
            raise IndexError(f"Scene index {scene_index} out of range [0, {self.n_scenes})")
        self.series = scene_index
        self.img.set_scene(scene_index)
        self._set_series_path()
    
    def set_tile(self, tile_index: int) -> None:
        """No-op for TIFF (no tile support)."""
        if tile_index != 0:
            logger.warning("TIFF does not support tiles. Ignoring set_tile().")
    
    def _get_dimension_order(self) -> str:
        """
        Determine the correct dimension order for bioio reader.
        
        Handles the case where tifffile uses 'S' (sample) instead of 'C' (channel).
        
        Logic:
        - If both 'S' and 'C' exist → use 'TCZYX' (prefer 'C', ignore spurious 'S')
        - If only 'S' exists → use 'TSZYX' (treat 'S' as channel)
        - If neither exists → use 'TCZYX' (standard order)
        
        Returns
        -------
        str
            Dimension order string to use with bioio's get_image_dask_data()
        """
        dims = self.img.dims.order
        has_s = 'S' in dims
        has_c = 'C' in dims
        
        if has_s and has_c:
            # Both exist: TCZYX; get_image_dask_data folds any real samples
            # into the channels (sample_layout), a singleton S is ignored.
            return 'TCZYX'
        elif has_s and not has_c:
            # Only S exists: treat as channel
            logger.debug(f"TIFF has 'S' dimension but no 'C'. Treating 'S' as channel dimension.")
            return 'TSZYX'
        else:
            # Standard case (no S, or has C)
            return 'TCZYX'
    
    def get_image_dask_data(self, **kwargs) -> da.Array:
        """
        Get image data as dask array.
        
        Returns actual dask.array (unlike TIFFDynaZarrReader which returns DynamicArray).
        Automatically handles 'S' (sample) vs 'C' (channel) dimension confusion.
        """
        try:
            dimensions_to_read = kwargs.get('dimensions_to_read', None)
            if dimensions_to_read in (None, 'TCZYX') and self.sample_layout is not None:
                # Channels *and* samples: every sample becomes a channel (C x S)
                from eubi_bridge.core.sample_channels import fold_dask
                return fold_dask(self.img.get_image_dask_data('TCZYXS'))
            if dimensions_to_read is None:
                # Auto-detect correct dimension order
                dimensions_to_read = self._get_dimension_order()

            return self.img.get_image_dask_data(dimensions_to_read)
        except Exception as e:
            raise RuntimeError(f"Failed to read TIFF data: {str(e)}") from e

    @property
    def sample_layout(self):
        """``(channels, samples)`` when the file has real channels *and*
        samples (folded into C x S channels), else None.  RGB without
        channels keeps its S -> C handling (``_get_dimension_order``)."""
        dims = self.img.dims
        if 'S' in dims.order and 'C' in dims.order and dims.S > 1 and dims.C > 1:
            return (dims.C, dims.S)
        return None


def _require_decoders(path: str, tif) -> None:
    """Raise MissingCodecError when tifffile needs imagecodecs for a series' compression
    (LZW, JPEG, JPEG 2000, ...) or predictor (floating point) and it is not installed:
    eubi-bridge-lite does not install it (Workplan DEP3). Said once, at open, instead of
    tifffile's ValueError from inside every chunk read. tifffile's own tables decide;
    any other lookup failure is left to the read, as before."""
    import tifffile
    from eubi_bridge.utils.errors import CODECS_FIX, MissingCodecError
    for series in tif.series:
        key = series.keyframe
        for table, value in ((tifffile.TIFF.DECOMPRESSORS, key.compression),
                             (tifffile.TIFF.PREDICTORS, key.predictor)):
            try:
                table[value]
            except KeyError as exc:
                said = str(exc.args[0]) if exc.args else str(exc)
                if "imagecodecs" in said:
                    raise MissingCodecError(
                        f"{path}: tifffile cannot decode it here: {said}. "
                        f"Fix: {CODECS_FIX}") from None


def read_tiff_image(input_path: str, aszarr: bool = True, **kwargs) -> ImageReader:
    """
    Read a TIFF or OME-TIFF file.
    
    Parameters
    ----------
    input_path : str
        Path to the TIFF file.
    aszarr : bool, default True
        If True, use dyna_zarr reader for high-performance I/O (returns DynamicArray).
        If False, use bioio-tifffile for better metadata extraction (returns dask array).
    **kwargs
        Additional keyword arguments.
        
    Returns
    -------
    ImageReader
        A reader instance implementing the ImageReader interface.
        - If aszarr=True: TIFFDynaZarrReader (high-performance, returns DynamicArray)
        - If aszarr=False: TIFFBioIOReader (metadata-rich, returns dask array)
    """
    if aszarr:
        logger.info(f"Reading TIFF with dyna_zarr (high-performance): {input_path}")
        import tifffile
        img = tifffile.TiffFile(input_path)
        try:
            _require_decoders(input_path, img)
        except BaseException:
            img.close()
            raise
        return TIFFDynaZarrReader(input_path, img, **kwargs)
    else:
        logger.info(f"Reading TIFF with bioio-tifffile: {input_path}")
        from bioio_tifffile.reader import Reader as reader
        kwargs['chunk_dims'] = 'YX'
        img = reader(input_path, **kwargs)
        return TIFFBioIOReader(input_path, img, **kwargs)
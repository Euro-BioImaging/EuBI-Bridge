"""The conversion path of eubi-bridge 0.2.0: micro-reader -> ome_zarr_pyramid.

A file is opened with micro-reader (else with the older readers, ``legacy_image.py``),
every image becomes an ome_zarr_pyramid ``Pyramid`` (``PyramidCollection.from_file``), the
job's settings are applied to each Pyramid by small stateless steps, and each output is
ONE ``IO().write_pyramid`` call.

Every case was compared with eubi-bridge 0.1.x's output (the reference set, and the golden
files of tests/_golden.py) before the 0.1.x path was retired (roadmap step 6; kept for
reference in ``legacy_0_1/``).
"""
from __future__ import annotations

import asyncio
import contextlib
import glob
import json
import logging
import os
import pathlib
import re
import shutil
import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from xml.sax.saxutils import escape as xml_escape
from typing import Optional

import numpy as np

from eubi_bridge.core.config_models import CHANNEL_WINDOWS
from eubi_bridge.core.output_store import (remove_partial_store, store_bytes,
                                           strip_output_suffix, with_output_suffix)
from eubi_bridge.utils.errors import InputError
from eubi_bridge.utils.table import is_na
from eubi_bridge.utils.logging_config import get_logger
from eubi_bridge.utils.path_utils import named_folder, output_stem

logger = get_logger(__name__)
#: colour notices already logged: a plate repeats one per well, so repeats go to debug
_COLOUR_NOTICES: set = set()

#: the suffixes put on micro-reader's route one group at a time, each checked against the
#: older readers first (the record below). After 0.4.2 the route no longer stops at this
#: list: every file micro-reader opens by its content is read by it (_open_micro), also
#: under a suffix not named here (a Luxendo experiment folder, a lone MetaMorph .stk,
#: .tf2 / .tf8 BigTIFFs); only FORMATS_SINCE still keeps a format off the route
FORMATS = (".ome.tif", ".ome.tiff",
           ".tif", ".tiff", ".lsm", ".btf",                # step 1c, group 1
           ".nd2", ".lif", ".oir",                         # group 2
           ".czi",                                          # groups 3-5
           ".ims",                                          # group 6
           # plate index files (0.3.2): Harmony Index(.idx).xml, CellVoyager .wpi / .mlf,
           # MetaXpress .HTD, IN Cell .xdce; a file micro-reader does not read goes to
           # the older readers as before
           ".xml", ".wpi", ".mlf", ".htd", ".xdce",
           # 0.3.2, checked against the older readers on the samples held: Leica XLEF
           # sets, Olympus OIB / OIF, MetaMorph .nd sets, DeltaVision, Micro-Manager
           # image-per-file acquisitions (their metadata.txt is the set's main file)
           ".xlef", ".oib", ".oif", ".nd", ".dv", ".r3d", ".r3d_d3d", "metadata.txt",
           # 0.3.3: Olympus / Evident VSI (FORMATS_SINCE), checked against the older
           # readers on the 9 samples held: the same pixels, except lossy JPEG 2000 tiles,
           # where Bio-Formats' decoder rounds 1 apart from OpenJPEG's (micro-reader's)
           ".vsi",
           # 0.3.3: slide TIFFs, checked against the older readers on the 20 samples held:
           # NDPI, SCN, QPTIFF and SVS give the same pixels on every level, except a JPEG
           # 2000 SVS (Bio-Formats' decoder off by up to 12; micro-reader equals OpenJPEG,
           # within 1 of OpenSlide); BIF tiles are placed by the scanner's joints, not
           # spread evenly as Bio-Formats does (micro-reader's decision, Real-Data Matrix
           # c010), and a BIF micro-reader refuses goes to the older readers
           ".svs", ".ndpi", ".scn", ".qptiff", ".bif",
           # 0.3.3: ICS (an .ids given is a part: its .ics is converted), checked against
           # the older readers on the 4 samples both read: the same pixels and pixel sizes
           ".ics",
           # 0.3.3: HDF5 (ilastik, BigDataViewer, Luxendo, Fiji / Vibez, Imaris parts); a
           # file of no layout micro-reader knows goes to eubi's own H5 reader as before.
           # Checked against that reader on the ilastik samples it converts: the same
           # values, now in t c z y x order with positive pixel sizes (it kept the file's
           # order, e.g. tyxc, and wrote 0.0); the other layouts it could not read
           ".h5", ".hdf5",
           # 0.3.3, checked against Bio-Formats on the samples held: MRC (.mrc, .map;
           # .mrcs / .st / .ali / .rec are the same format) the same values, rows top
           # first as Bio-Formats, but in z y x by the header's axis map, which Bio-Formats
           # ignores (EMD-3001.map); a 6.8 GB .mrc Bio-Formats cannot read equals mrcfile.
           # JPEG / PNG / BMP and Leica .lof identical; .xlif / .xlcf (which Bio-Formats
           # reads only through their .xlef) give the .xlef's images. Hamamatsu .ndpis
           # identical except one JPEG block where Bio-Formats' decoder differs from
           # libjpeg's (micro-reader equals libjpeg and PIL). Olympus .omp2info tiles are
           # .oir files (on the route); their mosaic places tiles nominally (micro-reader's
           # decision, Real-Data Matrix a006). OME companion (.companion.ome): the Bruker
           # set Bio-Formats cannot read converts
           ".mrc", ".mrcs", ".map", ".st", ".ali", ".rec",
           ".png", ".jpg", ".jpeg", ".bmp",
           ".xlif", ".xlcf", ".lof", ".ndpis", ".omp2info", ".companion.ome",
           # 0.3.3: plates micro-reader reads from 0.3.0 on (FORMATS_SINCE): Opera Flex,
           # ImageXpress HCS.ai, Cellomics; Columbus and scanR index files are .xml
           ".flex", ".jdce", ".c01",
           # 0.3.4: KLB, micro-reader's own reader: every time point (Bio-Formats keeps the
           # first of test.klb's 10), and no Java, so eubi-bridge-lite reads it too
           ".klb")
#: formats on the route only from a micro-reader release on (with an older one, the older
#: readers read them): VSI from 0.3.0, the first that fills a slide's unscanned tiles with
#: the ETS background colour, as Bio-Formats does (0.2.x left them black); the plate
#: formats micro-reader 0.3.0 added; KLB from 0.4.0, its first reader of it
FORMATS_SINCE = {".vsi": (0, 3, 0), ".flex": (0, 3, 0), ".jdce": (0, 3, 0),
                 ".c01": (0, 3, 0), ".klb": (0, 4, 0)}
#: micro-reader's name of the series index (micro-reader 0.1.0; it was "scene"). The
#: older readers (legacy_image) and the aggregative path name their index the same, so
#: one name serves every file; eubi's own option for it is series_index
SERIES = "series"
#: image indices outputs are selected by; every other index (block, excitation,
#: lifetime, a BigDataViewer file's sequence, ...) gives one output per value, its
#: name ending in the index (``_block1``, decision E-1)
INDICES = {SERIES, "tile", "view", "illumination"}
#: indices eubi-bridge has an option for that picks one value (0 by default): one output,
#: named as without the index
PICKED = {"phase": "phase_index", "rotation": "rotation_index"}
#: the image indices of a plate file (micro-reader's plates=True)
PLATE_INDICES = {"plate", "acquisition", "well", "field"}
#: micro-reader's plate formats (always plate acquisitions, even a one-well subset): with
#: as_plate unset they are written as plates; other formats only when 2+ wells hold images
PLATE_BACKENDS = {"harmony", "cv7000", "metaxpress", "incell",
                  # micro-reader 0.3.0
                  "flex", "columbus", "scanr", "cellomics", "jdce"}
#: eubi-bridge's channel_intensity_limits -> ozp's write_pyramid(windows=...); one table
#: with metadata updates (config_models.CHANNEL_WINDOWS)
WINDOWS = CHANNEL_WINDOWS
#: the multiscale name of an output with no image name of its own (a joined set)
NAME = "Series 0"


class NotYet(Exception):
    """micro-reader does not take this file here: the older readers read it."""


_warned_check_pixels = False


def _retired_settings(job) -> None:
    """Warn once per process for settings that no longer do anything here (roadmap
    decision 'D5: micro_check_pixels': retired; saved configs still load)."""
    global _warned_check_pixels
    if getattr(job.readers, "micro_check_pixels", False) and not _warned_check_pixels:
        _warned_check_pixels = True
        logger.warning(
            "micro_check_pixels no longer has an effect: micro-reader's pixels are not "
            "compared with the standard reader's any more. To compare, convert the file "
            "once more with pixel_reader='standard' and compare the two outputs.")


def _listed(path) -> bool:
    """Whether *path* has a suffix of FORMATS (else micro-reader may still read it by its
    content: _open_micro)."""
    return str(path).lower().endswith(FORMATS)


def _off_route(path) -> str:
    """Why a file named *path* is kept off micro-reader's route (FORMATS_SINCE: its format
    needs a newer micro-reader there), or ''. Every other file is offered to micro-reader,
    which decides by its content (_open_micro)."""
    name = str(path).lower()
    for ending, since in FORMATS_SINCE.items():
        if name.endswith(ending):
            from eubi_bridge.core.micro_source import micro_reader_version
            got = micro_reader_version()
            if got is not None and got < since:
                dots = ".".join
                return (f"{ending} files need micro-reader >={dots(map(str, since))} on its "
                        f"route (installed: {dots(map(str, got))})")
    return ""


def _micro_reason(job, suffix: bool = True) -> str:
    """Why micro-reader does not read this job's file here (the older readers do), or '';
    suffix=False leaves out the file's suffix (a part of a composite whose main file is
    on the route is read: _open_micro)."""
    if suffix:
        reason = _off_route(job.input_path)
        if reason:
            return reason
    if job.metadata.metadata_reader != "micro" or job.readers.pixel_reader != "micro":
        return "the standard reader was asked for"
    if job.readers.force_bioformats:
        return "force_bioformats"
    return ""


# -- the input ------------------------------------------------------------------------

def _positions(value, count: int, what: str) -> list:
    """eubi-bridge's index option ('all', an int, '0,2' or a list), as positions counted
    from 0 among the `count` the file has; positions out of range are skipped with a
    warning, and none left is an error."""
    if value == "all":
        wanted = list(range(count))
    elif isinstance(value, (list, tuple)):
        wanted = [int(v) for v in value]
    elif isinstance(value, str) and "," in value:
        wanted = [int(v.strip()) for v in value.split(",")]
    else:
        wanted = [int(value)]
    valid = [p for p in wanted if 0 <= p < count]
    if len(valid) < len(wanted):
        logger.warning(f"Skipping out-of-range {what} indices: {set(wanted) - set(valid)}")
    if not valid:
        counted = what if what.endswith("s") else f"{what}(s)"       # "series" stays
        # the user's choice, so one line (an InputError is a ValueError, as before)
        raise InputError(f"No valid {what} index in {sorted(set(wanted))}: the file has "
                         f"{count} {counted}, so valid indices are 0..{count - 1}.")
    return valid


def _check_positions(value, count: int, what: str, name: str, option: str) -> None:
    """A view / illumination index given for a file: refused when the file has none of
    them or none it names, positions it lacks skipped with a warning, as for series and
    tiles (review cycle 1, N-24: --view_index 3 on a file without views was ignored in
    silence). The default (0) and 'all' always fit."""
    if value == "all" or value == 0:
        return
    if count <= 1 and (not isinstance(value, list) or any(v != 0 for v in value)):
        raise InputError(f"{name} has no {what}s: {option} {value} has none to pick "
                         f"(leave it out).")
    _positions(value, count, what)


def _tile_positions(value, count: int, scene: int) -> list:
    """The tiles of one series that the mosaic_tile_index option selects, counted from 0
    among THIS series' tiles (0.1.5 used series 0's count for every series, roadmap 'Bug:
    scenes with different tile counts'); positions it lacks are skipped with a warning."""
    try:
        return _positions(value, count, "mosaic tile")
    except ValueError:
        logger.warning(f"Series {scene} has {count} tile(s): none of {value!r} is one of them")
        return []


def _multi(value):
    """eubi-bridge's view / illumination option: 'all', a list, '0,2' or one index."""
    if value == "all" or isinstance(value, (list, tuple)):
        return value
    if isinstance(value, str) and "," in value:
        return [int(v.strip()) for v in value.split(",")]
    return int(value)


def _chosen(option, count: int) -> list:
    """Positions an option picks among `count` (views / illuminations: out of range
    ones are dropped silently, as 0.1.5 did)."""
    wanted = list(range(count)) if option == "all" else (
        [int(option)] if np.isscalar(option) else [int(v) for v in option])
    return [v for v in wanted if 0 <= v < count]


def _values(keys, name) -> list:
    """The sorted values of index `name` among `keys` ([None] when it is not an index)."""
    found = sorted({dict(k)[name] for k in keys if name in dict(k)})
    return found or [None]


def _other_values(keys) -> list:
    """The combinations of the indices outside INDICES among *keys*, sorted: one tuple
    of (name, value) per output they ask for; ``[()]`` when there are none."""
    return sorted({tuple((k, v) for k, v in key if k not in INDICES) for key in keys})


def _other_suffix(other: tuple, varying) -> str:
    """The end of an output's name: the indices with more than one value in the file."""
    return "".join(f"_{name}{value}" for name, value in other
                   if name not in PICKED and name in varying)


def _picked(keys, readers, file_name: str) -> list:
    """*keys* with one value of each index in PICKED: the one its option asks for."""
    for name, option in PICKED.items():
        values = _values(keys, name)
        at = int(getattr(readers, option, 0) or 0)
        if values == [None]:
            if at:
                # cycle 2, R2-02: ignored with exit 0, unlike the other index options
                raise InputError(f"{file_name} has no {name}s: --{option} {at} has none to "
                                 f"pick (leave it out).")
            continue
        if not 0 <= at < len(values):
            raise InputError(f"No valid {name} index in [{at}]: {file_name} has "
                             f"{len(values)} {name}(s), so valid indices are "
                             f"0..{len(values) - 1}.")
        keys = [k for k in keys if dict(k).get(name) == values[at]]
    return keys


def _full_key(key: tuple, other: tuple, keys) -> tuple:
    """The key among *keys* of the image *key* selects, with the values *other*: index
    names in the file's order."""
    wanted = {**dict(key), **dict(other)}
    return next(k for k in keys if dict(k) == wanted)


def _key(scene, tile, view, illumination) -> tuple:
    out = [(SERIES, scene)] if scene is not None else []      # plate formats have no series
    for name, value in (("tile", tile), ("view", view), ("illumination", illumination)):
        if value is not None:
            out.append((name, value))
    return tuple(out)


def _joined(parts, path):
    """The parts joined along c (ozp's concatenate: they must agree in pixel size,
    position, shape and type), or a clear error saying why they cannot be."""
    from ome_zarr_pyramid import concatenate
    try:
        return concatenate(parts, axis="c")
    except ValueError as exc:
        # what the user asked for (--concat_views) cannot be: one line, no traceback
        raise InputError(
            f"{os.path.basename(path)}: its views / illuminations cannot be joined into one "
            f"image: {exc}. An OME-Zarr image has one pixel size and one position per axis "
            f"for all its channels, so images that differ in either cannot share it. "
            f"Convert without --concat_views / --concat_illuminations: each view / "
            f"illumination then becomes its own output, with its own pixel size and "
            f"position.") from exc


def _join_labels(pyr, group, parts, images, readers):
    """0.1.5's labels for joined channels: ``View{v}_Illu{i}_<name>`` (only the joined
    indices), view outermost. <name> is the file's own channel name (RGB samples of a
    named channel: ``"<name> R"`` / ..., as ``rgb_sample_channels`` names them); an
    unnamed channel takes the name of the same channel in the view's first image, else
    ``Ch{i}``."""
    def own_names(image, count):
        named = [getattr(ch, "name", None) for ch in image.metadata.channels]
        if len(named) == count:
            return named
        rgb = rgb_sample_channels(image)
        if named and rgb is not None and len(rgb) == count and count % len(named) == 0:
            samples = count // len(named)
            return [label if named[k // samples] else None
                    for k, (label, _) in enumerate(rgb)]
        return [None] * count

    labels, n, first_of_view = {}, 0, {}
    for (view, illumination), part, image in zip(group, parts, images):
        prefix = "_".join(([f"View{view}"] if readers.concat_views else [])
                          + ([f"Illu{illumination}"] if readers.concat_illuminations
                             else [])) + "_"
        count = len(part.meta.metadata["omero"]["channels"])
        names = own_names(image, count)
        fallback = first_of_view.setdefault(view, names)
        for idx, name in enumerate(names):
            name = name or (fallback[idx] if idx < len(fallback) else None) or f"Ch{idx}"
            labels[n] = {"label": f"{prefix}{name}"}
            n += 1
    return pyr.set_channels(labels)


class ReaderCapabilityError(RuntimeError):
    """The installed reader cannot decode this file at all (a codec it lacks: a TIFF
    compression micro-reader leaves to tifffile, without imagecodecs), so every output of
    the file would fail the same way: raised once, for the first output, and the file's
    other outputs are not tried."""


#: what micro-reader says when a codec is missing from the install: up to 0.4.1 "... needs
#: micro-reader's native module or the [codecs] extra"; from 0.4.2 "... needs a decoder that
#: is not installed: pip install ...", and for a TIFF compression it leaves to tifffile
#: "... is decoded by imagecodecs, which is (are) not installed"
CAPABILITY_GAPS = ("[codecs] extra", "native module", "a decoder that is not installed",
                   "imagecodecs, which is not installed", "imagecodecs, which are not installed")


def _capability_gap(exc: BaseException) -> bool:
    """Is *exc* micro-reader saying the install lacks a codec (``CAPABILITY_GAPS``)?"""
    try:
        from micro_reader import MicroReaderError
    except Exception:                           # noqa: BLE001 - no micro-reader: no
        return False
    return isinstance(exc, MicroReaderError) and any(s in str(exc) for s in CAPABILITY_GAPS)


class PlateFieldTilesError(ValueError):
    """A plate file whose fields hold several images (tiles), asked to be written as an
    NGFF plate, which holds one image per field."""


class _MicroFile:
    """A micro-reader File behind the loader's interface: ``indices``, ``image(key)``,
    ``close()``; for a plate file also ``plates`` and ``coordinate_systems``."""

    def __init__(self, f, plate: bool = False):
        self._f, self.path = f, f.path
        #: written as one NGFF plate (_convert_plate)
        self.is_plate = plate
        self.plates = getattr(f, "plates", None) or []
        self.coordinate_systems = getattr(f, "coordinate_systems", None)
        self._images = {tuple((k, v) for k, v in dict(img.index).items() if k != "resolution"):
                        img for img in f.images
                        if int(dict(img.index).get("resolution", 0)) == 0}
        self.indices = [dict(k) for k in self._images]

    def image(self, key):
        return self._images[tuple(key)]

    def close(self):
        self._f.close()


def _opened(path: str, tiles: str, **options):
    """micro-reader's file. Its MissingImagesWarning, parts of a set that are missing and read
    as zeros, goes to the run's log as a warning, where the user looks."""
    import warnings

    import micro_reader

    from eubi_bridge.core.micro_source import open_renamed
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        f = open_renamed(path, tiles=tiles, **options)
    missing = getattr(micro_reader, "MissingImagesWarning", ())
    for caught in seen:
        if issubclass(caught.category, missing):
            logger.warning(f"{os.path.basename(path)}: {caught.message}")
        else:
            warnings.warn_explicit(caught.message, caught.category, caught.filename, caught.lineno)
    return f


def _open_tiles(path: str, job) -> tuple:
    """``(file, tiles)``: *path* with its tiles stitched (as_mosaic, the default). A file whose
    tiles cannot be placed keeps them as images, with a warning; one micro-reader does not read
    at all raises from the second open as from the first."""
    import micro_reader

    options = dict(axes="tczyx", samples="channels", plates=True)
    if not job.readers.as_mosaic:
        return _opened(path, "separate", **options), "separate"
    try:
        return _opened(path, "mosaic", **options), "mosaic"
    except (micro_reader.UnsupportedFormatError, ValueError) as exc:
        f = _opened(path, "separate", **options)
        logger.warning(f"{os.path.basename(path)}: its tiles cannot be stitched ({exc}): they "
                       f"stay separate.")
        return f, "separate"


def _open_micro(job) -> _MicroFile:
    """The file opened with micro-reader, or ``NotYet`` when it is not micro-reader's."""
    import micro_reader

    from eubi_bridge.core.micro_source import (require_micro_reader,
                                               set_read_concurrency)
    reason = _micro_reason(job, suffix=False)
    if reason:
        raise NotYet(reason)
    # A file whose suffix is kept off the route (FORMATS_SINCE) may still be a part of a
    # composite whose main file is on it: micro-reader opens the main file, and the job
    # reads that. A file under a suffix FORMATS does not list is micro-reader's when it
    # opens it by its content: as a part, its main file is converted (a Harmony
    # measurement's side files, e.g. images/image.index.txt, open images/index.xml); as
    # its own main file, the file itself (a Luxendo experiment folder; until 0.4.2 these
    # went to the older readers, although micro-reader reads them)
    off_route = _micro_reason(job)
    listed = _listed(job.input_path)
    require_micro_reader()      # MicroReaderVersionError: a wrong micro-reader is no fallback
    # "auto": the cores over the conversions running at once until the file is open;
    # the memory plan narrows it to what the file's blocks leave room for
    from eubi_bridge.conversion.conversion_worker import _decode_sharers
    from eubi_bridge.core.memory import decode_threads
    set_read_concurrency(decode_threads(job.cluster.decode_threads, _decode_sharers(job.cluster)))
    path = str(job.input_path)
    try:
        # plates=True: a plate file is read as one (File.plates); other files are not
        # changed by it
        f, tiles = _open_tiles(path, job)
    except micro_reader.UnsupportedFormatError as exc:
        from eubi_bridge.conversion.dispatcher import _not_in_its_set
        if _not_in_its_set(str(exc)):
            # a side file of a set that does not list it (a CQ1 measurement's calibration
            # images): no image of its own, so no other reader either. Among several inputs
            # the run skips it (_report_failures), alone it fails in one line; the older
            # readers were tried first: a JVM started for nothing, and lite failed the run
            # with NeedsFullEubiBridge (review cycle 2, R2-07)
            raise InputError(f"{os.path.basename(path)}: {exc}") from None
        raise NotYet(off_route or f"micro-reader does not read it ({exc})") from exc
    except micro_reader.MicroReaderError as exc:
        if off_route:
            raise NotYet(f"{off_route}; micro-reader: {exc}") from exc
        if not listed:
            # a suffix micro-reader's route never named: the older readers, as before
            raise NotYet(f"micro-reader cannot read it ({exc})") from exc
        raise
    if off_route or not listed:
        main = str(f.path)
        itself = os.path.normcase(os.path.abspath(main)) == os.path.normcase(os.path.abspath(path))
        if off_route and (itself or _off_route(main)):
            f.close()
            raise NotYet(off_route)
        if itself:
            logger.info(f"{os.path.basename(path.rstrip('/' + os.sep)) or path}: read by "
                        f"micro-reader ({getattr(f, 'backend', None) or 'its format'}), by its "
                        f"content")
        else:
            logger.info(f"{path}: a part of {main}; converting {main}")
            job.input_path = path = main
    names = set().union(*(set(k) for k in f.indices)) - {"resolution"}
    if getattr(f, "plates", None):
        plate = _plate_or_not(f, job, names)
        if plate is not None:
            return plate
        f.close()                                  # as_plate=False: read without plates
        f = _opened(path, tiles, axes="tczyx", samples="channels", plates=False)
        names = set().union(*(set(k) for k in f.indices)) - {"resolution"}
    # tiles, views and illuminations of every format are micro-reader's (0.3.2; until
    # 0.3.1 those outside a CZI went to the older readers, as in 0.1.5), and so is every
    # other index (0.3.4)
    return _MicroFile(f)


#: the index options and the value that picks nothing out (their defaults)
INDEX_OPTIONS = {"series_index": "all", "mosaic_tile_index": "all", "view_index": "all",
                 "illumination_index": "all", "phase_index": 0, "rotation_index": 0}


#: the crop options: an output's region, "start,stop" per axis
RANGE_OPTIONS = ("time_range", "channel_range", "z_range", "y_range", "x_range")


def _range_text(value) -> str:
    """A range as it is typed: ``(0, 5)`` -> ``0,5``."""
    return ",".join(str(v) for v in value) if isinstance(value, (list, tuple)) else str(value)


def _refuse_indices_on_a_plate(f, job, name: str) -> None:
    """A file written as a plate is written whole: an index option choosing some of its
    images picks nothing there. Refused in one line naming --as_plate False, for every
    index option alike (review cycle 1, N-23: --series_index was ignored, the whole plate
    written; cycle 2, R2-01: --view_index / --illumination_index too, and a tile index
    gave PlateFieldTilesError's wrong advice). The defaults pick nothing out. A region
    (the crop ranges) is refused the same way (decision E-11)."""
    chosen = [(option, getattr(job.readers, option, None))
              for option, default in INDEX_OPTIONS.items()]
    chosen = [(o, v) for o, v in chosen
              if v not in (None, INDEX_OPTIONS[o]) and str(v) != str(INDEX_OPTIONS[o])]
    if chosen:
        f.close()
        given = " ".join(f"--{o} {v}" for o, v in chosen)
        raise InputError(f"{name} is read as a plate, which is written whole: {given} picks "
                         f"nothing there. To convert only those images, each as a store of "
                         f"its own, add --as_plate False; to convert the plate, leave "
                         f"{'it' if len(chosen) == 1 else 'them'} out.")
    # a region on a plate is refused for now (decision E-11): one range for every field
    # of every well is rarely what is meant, and plates seldom need cropping
    conversion = getattr(job, "conversion", None)
    ranges = [(option, getattr(conversion, option, None)) for option in RANGE_OPTIONS]
    ranges = [(o, v) for o, v in ranges if v is not None and str(v).strip() != ""]
    if ranges:
        f.close()
        given = " ".join(f"--{o} {_range_text(v)}" for o, v in ranges)
        raise InputError(f"{name} is read as a plate, which is written whole: a region "
                         f"({given}) is not applied to a plate. To crop its images, each "
                         f"written as a store of its own, add --as_plate False; to convert "
                         f"the plate, leave the range{'s' if len(ranges) > 1 else ''} out.")


def _plate_or_not(f, job, names: set):
    """For a file micro-reader read as a plate: the plate file to write as one NGFF plate,
    or None to read it without plates. as_plate unset: a plate when the format is a plate
    format (PLATE_BACKENDS) or the images sit in two or more wells, else per image (a CZI
    acquired on a plate holder; an info line); True: a plate; False: per image, with a
    warning. A plate whose fields hold several images (tiles, views) raises
    PlateFieldTilesError unless as_mosaic stitched them: an NGFF 0.4 / 0.5 / 0.6 plate holds one image per field (RFC 8
    keeps the tiles of a field as a sub-collection)."""
    path = os.path.basename(str(job.input_path))
    n_wells = sum(len(p.wells) for p in f.plates)
    wells_with_images = {(index.get("plate"), index.get("well")) for index in f.indices
                         if "well" in index}
    as_plate = job.readers.as_plate
    if as_plate is None:
        as_plate = (getattr(f, "backend", None) in PLATE_BACKENDS
                    or len(wells_with_images) >= 2)
        if not as_plate:
            logger.info(f"{path}: its images sit in one well of a plate; converted per "
                        f"image (as_plate=True writes it as a one-well NGFF plate)")
            return None
    elif not as_plate:
        logger.warning(
            f"{path} is a plate ({len(f.plates)} plate(s), {n_wells} wells) and is "
            f"converted with as_plate=False: each image becomes a store of its own, with "
            f"no plate, wells or fields. Leave as_plate unset, or set it to True, to write "
            f"one NGFF plate.")
        return None
    _refuse_indices_on_a_plate(f, job, path)
    field = sorted(PLATE_INDICES & names)
    per_field = {}
    for index in f.indices:
        if int(index.get("resolution", 0)) != 0:
            continue
        place = tuple(index.get(k) for k in field)
        per_field[place] = per_field.get(place, 0) + 1
    most = max(per_field.values(), default=1)
    # RFC 8 holds a field of several images (a sub-collection per field); NGFF 0.4 / 0.5
    # / 0.6 plates hold one image per field
    if most > 1 and job.conversion.ome_zarr_version != "rfc8":
        f.close()
        extra = sorted(names - PLATE_INDICES - {SERIES})
        raise PlateFieldTilesError(
            f"{path} is a plate whose fields hold up to {most} images each (they differ in "
            f"{extra or ['series']}); an NGFF {job.conversion.ome_zarr_version} plate holds "
            f"one image per field. Convert it with as_mosaic=True to stitch each field's "
            f"tiles into one image, with ome_zarr_version='rfc8' to keep the tiles (RFC 8 is "
            f"a draft), or with as_plate=False to write each image as a store of its own.")
    return _MicroFile(f, plate=True)


def _open_input(job):
    """``(file, reader)``: an OME-Zarr input read by ozp itself; else micro-reader's when
    it takes the file, else the older readers' (``LegacyFile``, roadmap step 2), with the
    reason micro-reader did not."""
    from eubi_bridge.core.micro_source import require_ozp
    from eubi_bridge.utils.path_utils import is_zarr_group, ome_zarr_kind
    require_ozp()               # OzpVersionError: an older ozp invents calibration
    if is_zarr_group(str(job.input_path)):
        kind = ome_zarr_kind(str(job.input_path))
        if kind in ("plate", "collection"):
            return _open_ngff_collection(job, kind), f"ome_zarr_pyramid (an OME-Zarr {kind})"
        if kind == "series":
            raise NotImplementedError(
                f"{os.path.basename(str(job.input_path))} is a bioformats2raw layout (a "
                f"series of images, no plate): eubi-bridge converts its images one at a "
                f"time. Convert a series' own group (<store>/0, <store>/1, ...) as an "
                f"image.")
        from eubi_bridge.conversion.legacy_image import NgffFile
        return NgffFile(job), "ome_zarr_pyramid (an OME-Zarr input)"
    if str(job.input_path).lower().endswith(".zip"):
        raise ValueError(f"{os.path.basename(str(job.input_path))} is a zip file: eubi-bridge "
                         f"does not read inside zip files. Unzip it first.")
    try:
        return _open_micro(job), "micro-reader"
    except NotYet as exc:
        from eubi_bridge.conversion.legacy_image import LegacyFile
        job.extra["micro_reader_said"] = str(exc)
        return LegacyFile(job), f"older readers ({exc})"


def _open_ngff_collection(job, kind: str):
    """An OME-Zarr plate input (NGFF 0.4 / 0.5 / 0.6, or an RFC 8 collection holding a
    plate), read by ozp, for the plate route: written as one NGFF plate again.
    as_plate=False is refused: an OME-Zarr plate's fields are not converted as stores
    of their own."""
    from ome_zarr_pyramid import PyramidCollection

    from eubi_bridge.conversion.legacy_image import NgffPlate
    from eubi_bridge.core.output_store import _ozp_target_args
    target, storage_options = _ozp_target_args(str(job.input_path))
    coll = PyramidCollection.from_zarr(target, storage_options=storage_options)
    if not coll.plates:
        raise NotImplementedError(
            f"{os.path.basename(str(job.input_path))} is an RFC 8 collection of "
            f"{len(coll)} image(s) with no plate: eubi-bridge converts an RFC 8 "
            f"collection as input only when it holds a plate. Convert each image's "
            f"own group as an image.")
    if job.readers.as_plate is False:
        raise ValueError(
            f"{os.path.basename(str(job.input_path))} is an OME-Zarr plate, converted "
            f"as one plate: as_plate=False (each field a store of its own) is not "
            f"supported for an OME-Zarr input. Leave as_plate unset, or convert a "
            f"field's own group (<plate>/<row>/<column>/<field>) as an image.")
    return NgffPlate(job, coll)


def _load_input_collection(job):
    """``(file, entries, reader)``: the opened file and one entry per output, each
    ``SimpleNamespace(pyramid, image, scene, tile, series_path, basename, name_scene,
    name_tile)`` in eubi's terms (scene = the series; scene / tile / view / illumination
    = positions among the file's own values), named as 0.1.5 names them (``_scene<N>``,
    kept: plan 8.32). The outputs are chosen from the file's index first; only their
    images are read."""
    from ome_zarr_pyramid import PyramidCollection

    from eubi_bridge.core.output_store import _ozp_version

    f, reader = _open_input(job)
    if getattr(f, "is_plate", False):
        # a plate is written whole: an index option is refused (an OME-Zarr plate input
        # too, which does not pass _plate_or_not)
        _refuse_indices_on_a_plate(f, job, os.path.basename(str(job.input_path)))
        # one NGFF plate for the whole file (_convert_plate)
        return f, [SimpleNamespace(plate=True)], reader + ", as a plate"
    try:
        path = str(job.input_path)
        readers = job.readers
        plans, tiled = _plan_outputs(f, job)

        # only the images the outputs need, read one at a time
        needed = list(dict.fromkeys(k for _, plan_keys, _ in plans for k in plan_keys))
        images = {k: f.image(k) for k in needed}
        version = _ozp_version(job.conversion.zarr_format, job.conversion.ome_zarr_version)
        # the file's coordinate systems (micro-reader; an OME-Zarr input's own), so each
        # output keeps the system its position is in (spatial plan 9.18); readers that
        # name none leave the images unplaced
        coll = PyramidCollection.from_file(
            SimpleNamespace(images=[images[k] for k in needed], path=path,
                            coordinate_systems=getattr(f, "coordinate_systems", None)),
            version=version,            # each named after its image
            # keep_existing_resolutions: the file's stored levels too (folded into the
            # image's Pyramid by from_file)
            resolutions="all" if job.downscale.keep_existing_resolutions else "base")
        source = getattr(f, "source_pyramid", None)
        if source is not None:
            warn_labels_not_written(path, [source])
        entries = []
        for entry, plan_keys, group in plans:
            if group is None and source is not None and job.downscale.keep_existing_resolutions:
                # an OME-Zarr input keeping its levels: the input Pyramid itself (its
                # own scales per level, as 0.1.x wrote them), named after its image
                entry.pyramid = source.rename(images[plan_keys[0]].name or NAME)
            elif group is None:
                # coll.pyramid(key): the image stamped with its system (3.26)
                entry.pyramid = coll.pyramid(plan_keys[0])
                if source is not None:
                    _warn_time_origin(source)
                # an OME-Zarr input's other coordinate systems and transformations
                # (carry_foreign_transforms); None for every other reader
                entry.foreign_source = source
            else:
                # RGB samples named per part first (plain white channels), then the
                # joined labels View{v}_Illu{i}_<name> over them, as 0.1.5 wrote them
                parts = [apply_rgb_channels(coll.pyramid(k), images[k]) for k in plan_keys]
                entry.pyramid = _join_labels(_joined(parts, path), group, parts,
                                             [images[k] for k in plan_keys], readers)
                entry.rgb_named = True
                # 0.1.5 kept the LAST joined image's wavelengths and position
                entry.pyramid.acquisition = getattr(parts[-1], "acquisition", None)
            entry.image = images[plan_keys[-1]]
            if not tiled:
                entry.name_tile = None
            entries.append(entry)
        return f, entries, reader
    except BaseException:
        f.close()
        raise


def list_images(job) -> list[dict] | None:
    """The images a conversion of *job* writes, each as the index options that name it
    alone: ``{"series_index": s}``, with ``view_index`` / ``illumination_index`` when the
    file's views / illuminations are written one by one (joined ones stay one image).
    Tiles are never split (they follow the mosaic setting), nor are the indices with no
    option of their own (block, excitation, ...). None for a plate, which is written
    whole. Opens the file and reads no pixels (a batch row's Expand, decision E-11).

    Lists what micro-reader (or ozp, for an OME-Zarr input) reads; a file only the
    standard reader takes is refused (InputError): its series are Bio-Formats', which
    micro-reader may count differently, and the GUI does not start Java to ask."""
    from eubi_bridge.utils.path_utils import is_zarr_group
    path = str(job.input_path)
    if is_zarr_group(path) or path.lower().endswith(".zip"):
        f, _ = _open_input(job)
    else:
        from eubi_bridge.core.micro_source import require_ozp
        require_ozp()
        try:
            f = _open_micro(job)
        except NotYet as exc:
            raise InputError(
                f"{os.path.basename(path)}: its images are not listed, because micro-reader "
                f"does not read it ({exc}). Set series_index (and the view and illumination "
                f"indices) on its rows by hand.") from None
    try:
        if getattr(f, "is_plate", False):
            return None
        plans, _ = _plan_outputs(f, job)
    finally:
        f.close()
    found = []
    for entry, _, _ in plans:
        picks = {"series_index": entry.scene}
        if entry.view is not None:
            picks["view_index"] = entry.view
        if entry.illumination is not None:
            picks["illumination_index"] = entry.illumination
        if picks not in found:
            found.append(picks)
    return found


def _plan_outputs(f, job):
    """``(plans, tiled)``: one ``(entry, keys, group or None)`` per output of the opened
    file *f*, chosen from its index by the job's index options; *tiled*: a series has
    several tiles. An entry's ``view`` / ``illumination`` is the position it was chosen
    by when they are written one by one, else None."""
    path = str(job.input_path)
    readers = job.readers
    keys = [tuple((k, v) for k, v in index.items()) for index in f.indices]
    keys = _picked(keys, readers, os.path.basename(path))
    stem = job.resolved_basename or output_stem(path)
    file = pathlib.Path(path)

    scene_values = _values(keys, SERIES)
    scenes = _positions(readers.series_index, len(scene_values), "series")
    n_scenes = len(scene_values)
    concat_views, concat_illus = readers.concat_views, readers.concat_illuminations
    view_option = _multi(readers.view_index)
    illu_option = _multi(readers.illumination_index)
    # a file's views / illuminations are each an output of their own, named by their
    # position, whichever the options pick: 0.1.5 wrote view_index 0 (its default then)
    # as the plain image, so a batch row expanded to view 0 lost the "_view0" that 'all'
    # writes (E33)
    first = [k for k in keys if dict(k).get(SERIES) == scene_values[scenes[0]]]
    n_views_file = len([v for v in _values(first, "view") if v is not None]) or 1
    n_illus_file = len([v for v in _values(first, "illumination") if v is not None]) or 1
    _check_positions(view_option, n_views_file, "view", os.path.basename(path),
                     "--view_index")
    _check_positions(illu_option, n_illus_file, "illumination",
                     os.path.basename(path), "--illumination_index")
    apart = n_views_file > 1 or n_illus_file > 1

    option = readers.mosaic_tile_index
    plans, tiled = [], False                  # (entry, keys, group or None)
    by_scene = [[k for k in keys if dict(k).get(SERIES) == scene_values[scene]]
                for scene in scenes]
    varying = {name for key in keys for name, _ in key if len(_values(keys, name)) > 1}
    for scene, here, other in ((s, [k for k in scoped if set(o) <= set(k)], o)
                               for s, scoped in zip(scenes, by_scene)
                               for o in _other_values(scoped)):
        more = _other_suffix(other, varying)
        tile_values = _values(here, "tile")
        views, illus = _values(here, "view"), _values(here, "illumination")
        tiled = tiled or len(tile_values) > 1
        if option is None:
            # no tile asked for: the scene's first tile (a file without tiles: the
            # whole image), and no tile in the name or the acquisition block
            picked = [None]
        else:
            picked = _tile_positions(option, len(tile_values), scene)
        for tile in picked:
            tile_value = tile_values[tile or 0]
            if not apart:
                key = _full_key(_key(scene_values[scene], tile_value, views[0], illus[0]),
                                other, here)
                plans.append((SimpleNamespace(
                    scene=scene, tile=tile, view=None, illumination=None,
                    series_path=f"{path}_{scene}" + (f"_tile{tile}" if tile else "") + more,
                    basename=stem + more, other_index=bool(more),
                    name_scene=scene if n_scenes > 1 else None, name_tile=tile),
                    [key], None))
                continue
            # views / illuminations, as 0.1.5's load_views_illuminations
            tile_named = tile if tile is not None and len(tile_values) > 1 else None
            combos = [(v, i) for v in _chosen(view_option, len(views))
                      for i in _chosen(illu_option, len(illus))]
            if concat_views and concat_illus:
                groups = [combos] if combos else []
            elif concat_views:
                groups = [[c for c in combos if c[1] == i]
                          for i in dict.fromkeys(c[1] for c in combos)]
            elif concat_illus:
                groups = [[c for c in combos if c[0] == v]
                          for v in dict.fromkeys(c[0] for c in combos)]
            else:
                groups = [[c] for c in combos]
            for group in groups:
                view, illumination = group[-1]
                suffix = more
                if n_views_file > 1:
                    suffix += "_view_concat" if concat_views else f"_view{view}"
                if n_illus_file > 1:
                    suffix += "_illu_concat" if concat_illus else f"_illu{illumination}"
                if tile_named is not None:
                    suffix += f"_tile{tile_named}"
                group_keys = [_full_key(_key(scene_values[scene], tile_value, views[v],
                                             illus[i]), other, here) for v, i in group]
                plans.append((SimpleNamespace(
                    scene=scene, tile=tile_named,
                    view=view if n_views_file > 1 and not concat_views else None,
                    illumination=(illumination if n_illus_file > 1 and not concat_illus
                                  else None),
                    series_path=str(file.parent / (file.stem + suffix + file.suffix)),
                    basename=stem + suffix,
                    name_scene=scene if n_scenes > 1 else None, name_tile=None),
                    group_keys,
                    group if (concat_views or concat_illus) else None))
    if not plans:
        counts = {s: len(_values([k for k in scoped], "tile"))
                  for s, scoped in zip(scenes, by_scene)}
        tiled_scenes = {s: n for s, n in counts.items() if n > 1}
        if not tiled_scenes:
            # a chosen tile index already reads the tiles apart (as_mosaic off,
            # _a_chosen_tile_is_a_tile): a file with none has no tiles at all (cycle 2,
            # R2-03: the reason sent the user to --as_mosaic False, which changes nothing)
            raise InputError(f"{os.path.basename(path)} has no tiles: "
                             f"--mosaic_tile_index {option} has none to pick (leave it "
                             f"out).")
        reason = "; ".join(f"series {s} has {n} tiles (0..{n - 1})"   # cycle 1, N-24
                           for s, n in tiled_scenes.items())
        raise InputError(f"No valid mosaic tile index in {option!r} for "
                         f"{os.path.basename(path)}: {reason}.")

    return plans, tiled


# -- plates ------------------------------------------------------------------------------

def _plate_outputs(f, job) -> list:
    """``[(plate number, output path)]``: ``<file>.zarr``, or ``<file>_plate<n>.zarr`` for
    each plate of a file holding several."""
    from eubi_bridge.conversion.conversion_worker import _generate_output_path
    path = str(job.input_path)
    stem = job.resolved_basename or output_stem(path)
    folder = named_folder(path)
    if not job.resolved_basename and folder is not None:
        # an index file with a fixed name (Harmony Index.idx.xml, CellVoyager
        # MeasurementData.mlf, scanR experiment_descriptor.xml) or a plate's data file
        # (Cellomics .C01, a NIS-Elements run's .nd2): the plate is named after its
        # folder (a batch names it so already: resolved_basename)
        stem = os.path.basename(folder)
    many = len(f.plates) > 1
    return [(n, _generate_output_path(job.output_path, path,
                                      resolved_basename=f"{stem}_plate{n}" if many else stem,
                                      zip_output=job.conversion.zip_output))
            for n in range(len(f.plates))]


async def _convert_plate(f, job, plate: int, output_path: str) -> None:
    """Plate `plate` of the file as ONE NGFF plate store, in the OME-Zarr version asked
    for (0.4, 0.5, 0.6 or RFC 8): every field gets the job's settings (``_prepared``),
    then ozp writes the plate with eubi's own writer for each field (chunks, shards,
    codecs, memory budget, OME-XML). The fields keep their coordinate systems: the
    systems' axes are filled from the fields as written (spatial plan 3.12)."""
    import dataclasses

    from ome_zarr_pyramid import PyramidCollection
    from ome_zarr_pyramid.core.eubi_keys import key_from_json
    from ome_zarr_pyramid.core.plates import file_stem, tree_from_file

    from eubi_bridge.conversion.conversion_worker import (_memory_plan_for,
                                                          _warn_unused_writer_settings)
    from eubi_bridge.core.output_store import _ozp_target_args, _ozp_version, store_exists
    conv = job.conversion
    if not conv.overwrite and store_exists(output_path):
        raise FileExistsError(
            f"Output already exists: '{output_path}'. Refusing to convert with "
            f"overwrite=False — the existing dataset was left untouched. Enable overwrite "
            f"to replace it, or choose a different output.")
    keys = [tuple(index.items()) for index in f.indices]
    outside = [k for k in keys if "plate" not in dict(k)]
    if outside and plate == 0:
        # a CZI's slide preview, a label picture: in the file, not in any plate
        logger.warning(
            f"{os.path.basename(str(job.input_path))}: {len(outside)} image(s) of the file "
            f"are not part of a plate and are not written (e.g. {dict(outside[0])}). "
            f"Convert with as_plate=False to write every image as a store of its own.")
    images = {k: f.image(k) for k in keys}
    source = SimpleNamespace(images=[images[k] for k in keys], path=f.path,
                             plates=f.plates, coordinate_systems=f.coordinate_systems)
    version = _ozp_version(conv.zarr_format, conv.ome_zarr_version)
    # an OME-Zarr plate input (NgffPlate) is a collection already
    read = getattr(f, "collection", None)
    coll = read if read is not None else PyramidCollection.from_file(
        source, version=version,
        resolutions="all" if job.downscale.keep_existing_resolutions else "base")
    # the job's settings on every field, before the plate is built: squeeze or crop can
    # change a field's axes, and the plate's systems and scenes follow the fields as
    # written
    processed, xmls = {}, {}
    for key in coll:
        # a field has no series or tile index of eubi's: its place is plate, well, field
        # an OME-Zarr 0.6 plate's fields keep their other systems (carry_foreign_transforms)
        entry = SimpleNamespace(pyramid=coll.pyramid(key), image=images[key],
                                series_path=str(f.path), scene=None, tile=None,
                                foreign_source=read[key] if read is not None else None)
        # the field's OME-XML is built here, once, with its acquisition block, as an
        # image's is; write_field hands it over
        processed[key], xmls[key] = _prepared(entry, job, output_path)
    if read is None:
        # the plate's fields as a whole: one line per input
        shown = [SimpleNamespace(pyramid=coll[key], image=images[key]) for key in coll]
        _warn_uncalibrated(job, shown)
        _warn_ragged(job, shown)
    _warn_dtype(job, [SimpleNamespace(pyramid=pyr) for pyr in processed.values()])
    systems = [dataclasses.replace(cs, axes=None)
               for cs in coll.coordinate_systems.values()]
    tree = (tree_from_file(source, processed, name=file_stem(f.path)) if read is None
            else _tree_with(read, processed))
    written = PyramidCollection(processed, name=f.path, tree=tree,
                                coordinate_systems=systems, system_of=coll.system_of)
    _warn_unused_writer_settings(job.cluster)

    # several fields at once (ozp's images_at_once; older ozp and RFC 8: one at a time)
    import inspect

    from ome_zarr_pyramid.core.ngff_plate import write_plate as _ngff_write_plate
    at_once = 1
    if ("images_at_once" in inspect.signature(_ngff_write_plate).parameters
            and conv.ome_zarr_version != "rfc8"):
        at_once = _fields_at_once(list(processed.values()), job)
    concurrent = {"images_at_once": at_once} if at_once > 1 else {}
    if at_once > 1:
        logger.info(f"{os.path.basename(str(output_path))}: {len(processed)} fields, "
                    f"{at_once} written at once")

    def write_field(pyr, target, **_):
        # one field, written as eubi writes an image (the plate's own version: ozp hands
        # each field over in it; RFC 8: the collection document is ozp's); the fields
        # written at once share the scene's memory and threads
        budget, region = _memory_plan_for(pyr.base_array, job)
        if at_once > 1:
            budget, region = _field_share(pyr.base_array, job, budget, at_once)
        xml = None
        if conv.save_omexml:
            # ozp hands over a copy stamped with the field's key (eubi:index)
            index = pyr.meta.custom_blocks.get("eubi:index")
            key = key_from_json(index) if index is not None else None
            xml = xmls.get(key)
            if xml is None:
                xml = ome_xml(pyr, np.dtype(conv.dtype or pyr.base_array.dtype))
        _write(pyr, str(target), job, scene_budget_mb=budget, region_size_mb=region,
               xml=xml, image_only=True, scenes_at_once=at_once)

    with _replaced_on_success(output_path, conv.overwrite) as path:
        target, storage_options = _ozp_target_args(path)
        await asyncio.to_thread(written.write_plate, target, plate=plate,
                                version=conv.ome_zarr_version, overwrite=conv.overwrite,
                                storage_options=storage_options, writer=write_field,
                                **concurrent)


def _fields_at_once(pyramids, job) -> int:
    """How many fields of a plate are written at the same time: one per write thread,
    while each still has four times the largest field's size of the scene's memory (the
    field read, its levels and their encoded chunks). Fields as big as a usual image
    (a slide, a large z-stack) are written one at a time, with every thread."""
    from eubi_bridge.conversion.conversion_worker import (_image_mb, _memory_plan_for,
                                                          _threads_per_scene)
    if len(pyramids) < 2:
        return 1
    biggest = max((_image_mb(p.base_array) or 0.0) for p in pyramids)
    if biggest <= 0:
        return 1
    budget, _ = _memory_plan_for(pyramids[0].base_array, job)
    threads = _threads_per_scene(job.cluster)
    return max(1, min(threads, len(pyramids), int(budget // (4.0 * biggest))))


def _field_share(array, job, budget: float, at_once: int) -> tuple:
    """``(write budget, region size)`` in MB of one of `at_once` fields written at the
    same time: the scene's budget and threads divided between them."""
    from eubi_bridge.conversion.conversion_worker import (_image_mb, _is_micro,
                                                          _threads_per_scene)
    from eubi_bridge.core import memory
    share = budget / at_once
    threads = max(1, _threads_per_scene(job.cluster) // at_once)
    region = memory.region_mb(job.cluster.region_size_mb, share, threads,
                              image_mb=_image_mb(array), jvm=not _is_micro(job))
    return share, region


@contextmanager
def _replaced_on_success(output_path: str, overwrite: bool):
    """The path to write to. A local store that overwrite would replace is written beside it
    and takes its place only when the write succeeds: a failed run must not leave a broken
    store, valid-looking, where a good one stood. Needs room for both meanwhile. The old store
    goes aside by a rename, which either happens or leaves it whole, and is deleted last.
    Anything else (a new store, a remote one) is written where it goes."""
    if not (overwrite and os.path.isdir(output_path)):
        yield output_path
        return
    stem = strip_output_suffix(str(output_path).rstrip("/\\"))
    shown = os.path.basename(str(output_path).rstrip("/\\"))
    for stale in glob.glob(f"{glob.escape(stem)}.*-*.zarr"):         # of a killed run
        if LEFT_BESIDE.fullmatch(os.path.basename(stale)[len(os.path.basename(stem)):]):
            replaced = ".replaced-" in os.path.basename(stale)
            remove_partial_store(stale, "left by an earlier run that was stopped", shown,
                                 kind="old, set-aside" if replaced else "partly written")
    _warn_room(output_path)
    token = uuid.uuid4().hex[:8]
    beside, aside = f"{stem}.writing-{token}.zarr", f"{stem}.replaced-{token}.zarr"
    try:
        yield beside
        try:
            os.replace(output_path, aside)
        except OSError as exc:
            raise InputError(f"{output_path} is in use and stays as it was: close what has it "
                             f"open and run again ({exc}).") from exc
        try:
            os.replace(beside, output_path)
        except OSError:
            os.replace(aside, output_path)
            raise
    finally:
        # still there only when the new store was not finished: the old one stays
        remove_partial_store(beside, f"the overwrite did not finish; the old {shown} stays "
                                     f"as it was", shown)
    shutil.rmtree(aside, ignore_errors=True)
    if os.path.exists(aside):
        logger.warning(f"{aside}: the replaced store could not be removed: delete it by hand.")


#: the name of a store beside the one being replaced, after the stem
LEFT_BESIDE = re.compile(r"\.(writing|replaced)-[0-9a-f]{8}\.zarr")


def _warn_room(store: str) -> None:
    """A line when the drive has less room than the store being replaced takes: both stand
    until the new one is finished."""
    size = store_bytes(store)
    free = shutil.disk_usage(store).free
    if free < size:
        logger.warning(f"{store}: --overwrite keeps the old store until the new one is written, "
                       f"which needs about {size / 1e9:.1f} GB; {free / 1e9:.1f} GB are free.")


def _warn_time_origin(source) -> None:
    """An OME-Zarr input's translation along t: outputs built from its image start at 0."""
    meta = source.meta
    origin = dict(zip(meta.axis_order, meta.get_translation(meta.resolution_paths[0]) or ())).get("t")
    if origin:
        logger.warning(f"{meta.multiscales.get('name') or 'The input'}: its time origin "
                       f"({origin}) is not kept: the output starts at time 0.")


def warn_labels_not_written(path: str, pyramids) -> None:
    """One warning when OME-Zarr input images hold label images: eubi-bridge writes the
    images only (label images would have to follow the squeeze, crop and downscaling)."""
    names, holding = set(), 0
    for pyr in pyramids:
        try:
            found = list(pyr.labels.keys())
        except Exception:                                  # noqa: BLE001 - none read
            found = []
        if found:
            holding += 1
            names.update(found)
    if holding:
        name = os.path.basename(path.rstrip("/\\"))
        logger.warning(
            f"{name}: {holding} image(s) hold label images "
            f"({', '.join(sorted(names))}); they are not written: eubi-bridge converts "
            f"the images only.")


def _tree_with(read, processed: dict):
    """A copy of the tree of OME-Zarr plate `read` (``PyramidCollection.from_zarr``) whose
    fields hold the `processed` pyramids, keyed as `read` is: the plate, its rows,
    columns, acquisitions and wells as the input has them. The input's tree is not
    changed. A field's path is the last part of its own: an RFC 8 tree names it from the
    collection's root (``./B/2/0``), which ozp 0.4 / 0.5.0 wrote inside the well again
    (``B/2/B/2/0``; a 0.6 plate then lost every field's position)."""
    import dataclasses
    key_of = read._key_of_nodes()      # ozp >= 0.4.0: the writers' own node -> key map
    tree = read.tree.copy()
    for node, copied in zip(read.tree.walk(), tree.walk()):
        key = key_of.get(id(node))
        if key in processed:
            copied.pyramid = processed[key]
            if copied.path is not None and "/" in copied.path.path.strip("/"):
                own = copied.path.path.strip("/").rsplit("/", 1)[-1]
                copied.path = dataclasses.replace(copied.path, path=own)
    return tree


# -- the job's settings, one step each (Pyramid in, Pyramid out) -------------------------

def _shim(pyr) -> SimpleNamespace:
    """What conversion_worker's parse_* helpers read (``axes``, ``scaledict``,
    ``unitdict``), from a Pyramid: the job's settings are parsed as in 0.1.x."""
    meta = pyr.meta
    axes = meta.axis_order
    scales = meta.get_scale(meta.resolution_paths[0])
    units = dict(zip(axes, meta.unit_list))
    return SimpleNamespace(axes=axes, scaledict=dict(zip(axes, scales)),
                           unitdict={ax: u for ax, u in units.items() if u})


def _origin(image, units: dict) -> dict:
    """The image's stage position in its scale units, as eubi-bridge's ``origindict``
    (micro_source.micro_extras): every axis the file positions, or {} when a unit does
    not convert."""
    origin = {}
    for axis, q in image.metadata.position.items():
        try:
            origin[axis] = float(q.to(units.get(axis) or "micrometer").value)
        except KeyError:
            return {}
    return origin


#: where ome_zarr_pyramid keeps what it has no field for of an NGFF 0.6 multiscale
#: (ome_zarr_pyramid.core.ngff06.STASH): other coordinate systems and the transformations
#: between them
_STASH = "eubi:ngff06"


def carry_foreign_transforms(pyr, source, output_path: str = ""):
    """An OME-Zarr 0.6 input's other coordinate systems and the transformations between
    them (an affine to a registered frame, a scale to an array system, ...) go on to the
    output, as written: they were read by ome_zarr_pyramid but the output Pyramid is built
    from the image's scales alone. They describe the input's axes and pixel grid, so they
    are carried only while the output still has them (same axes, scale and position);
    after a squeeze, crop, rescale or axis change they would point at the wrong pixels, and
    are dropped with a warning that says so. Written as NGFF 0.4 / 0.5 they are kept
    under ``eubi:ngff06`` with the writer's warning."""
    if source is None:
        return pyr
    stash = (getattr(source.meta, "multiscales", None) or {}).get(_STASH) or {}
    foreign = {k: v for k, v in stash.items()
               if k in ("intrinsic", "coordinateSystems", "coordinateTransformations")}
    if not foreign.get("coordinateSystems") and not foreign.get("coordinateTransformations"):
        return pyr
    s_meta, o_meta = source.meta, pyr.meta
    s_path, o_path = s_meta.resolution_paths[0], o_meta.resolution_paths[0]
    same = (s_meta.axis_order == o_meta.axis_order
            and np.allclose(s_meta.get_scale(s_path), o_meta.get_scale(o_path), rtol=1e-6)
            and np.allclose(s_meta.get_translation(s_path) or 0.0,
                            o_meta.get_translation(o_path) or 0.0, rtol=1e-6, atol=1e-9))
    if not same:
        logger.warning(
            f"{os.path.basename(str(output_path))}: the input's other NGFF coordinate "
            f"systems and transformations ({', '.join(c.get('name', '?') for c in foreign.get('coordinateSystems') or [])}) "
            f"are not written: the output's axes, pixel size or position differ from the "
            f"input's (squeeze, crop, rescale, ...), so they would point at the wrong pixels.")
        return pyr
    pyr.meta.multiscales[_STASH] = {**dict(pyr.meta.multiscales.get(_STASH) or {}),
                                    **{k: json.loads(json.dumps(v)) for k, v in foreign.items()}}
    return pyr


def rgb_sample_channels(image) -> Optional[list]:
    """``[(label, colour), ...]`` for the channels the RGB samples of *image* become
    (sample_channels, the same rule as the older readers' ``expand_channel_metadata``),
    or None when its pixels have no samples: each channel of S samples -> ``"<name> R"``
    / ``G`` / ``B`` (``A``), tinted red / green / blue; one unnamed channel -> no label
    (``Channel 0/1/2`` where it is written), tinted too. Colours as six hex digits;
    white where none applies."""
    from eubi_bridge.core.sample_channels import sample_channel_labels
    source = getattr(image, "source", image)
    axes = str(getattr(source, "axes", ""))
    if "s" not in axes:
        return None
    samples = int(source.shape[axes.index("s")])
    channels = int(source.shape[axes.index("c")]) if "c" in axes else 1
    # the stored image's channels: micro-reader 0.3.0 already lists one per sample on
    # the folded image ("<name> R", ...), which would leave a named channel unnamed here
    described = list((getattr(source, "metadata", None) or image.metadata).channels)
    names = ([getattr(ch, "name", None) for ch in described] if len(described) == channels
             else [None] * channels)
    return [(label, color.lstrip("#").upper() if color else "FFFFFF")
            for label, color in sample_channel_labels(names, samples)]


def apply_rgb_channels(pyr, image):
    """eubi-bridge's names and colours for RGB samples read as channels
    (``rgb_sample_channels``); other images get colours for the channels the file gives
    none (``fill_channel_colors``). The job's channel labels and colours are applied
    after (``apply_channels``) and win."""
    channels = rgb_sample_channels(image)
    if channels is None:
        return fill_channel_colors(pyr, image)
    return pyr.set_channels({i: {"label": label or f"Channel {i}", "color": color}
                             for i, (label, color) in enumerate(channels)})


def wavelength_color(nanometers: float) -> Optional[str]:
    """The colour of light of this wavelength, as six hex digits (Dan Bruton's
    approximation of the visible spectrum, 380-780 nm, at full brightness); beyond it
    violet / deep red: a far-red dye (Cy5, 670 nm) is shown red. None for a wavelength
    outside 300-1000 nm (no emission wavelength of a fluorophore)."""
    w = float(nanometers)
    if not 300 <= w <= 1000:
        return None
    w = min(max(w, 380.0), 700.0)
    if w < 440:
        r, g, b = (440 - w) / 60, 0.0, 1.0
    elif w < 490:
        r, g, b = 0.0, (w - 440) / 50, 1.0
    elif w < 510:
        r, g, b = 0.0, 1.0, (510 - w) / 20
    elif w < 580:
        r, g, b = (w - 510) / 70, 1.0, 0.0
    elif w < 645:
        r, g, b = 1.0, (645 - w) / 65, 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0
    peak = max(r, g, b)
    return "".join(f"{round(255 * v / peak):02X}" for v in (r, g, b))


#: common dyes and fluorescent proteins by a channel's name (letters and digits only,
#: lower case; the first key found in the name wins, so longer keys come first) ->
#: their emission peak in nm, for a file that names its channels but gives no colour
#: nor wavelength (a DeltaVision file: DAPI / FITC / RD-TR-PE / CY-5)
DYE_EMISSION_NM = (
    ("hoechst", 461), ("dapi", 461), ("bfp", 445), ("cfp", 475), ("alexa405", 421),
    ("fitc", 519), ("egfp", 509), ("gfp", 509), ("alexa488", 519), ("af488", 519),
    ("a488", 519), ("yfp", 527), ("tritc", 576), ("cy3", 570), ("alexa555", 565),
    ("alexa568", 603), ("rfp", 584), ("mcherry", 610), ("texasred", 615), ("rdtr", 615),
    ("alexa594", 617), ("af594", 617), ("a594", 617), ("cy55", 694), ("cy5", 670),
    ("alexa647", 668), ("af647", 668), ("a647", 668), ("cy7", 776),
)


#: transmitted-light channels by name (letters and digits only, lower case): shown white,
#: as they are (an OME file's white, Color -1, is also OME's default and reads as none)
TRANSMITTED_NAMES = {"bf", "dic", "tl", "dpc", "ph", "phase", "pc", "trans"}
TRANSMITTED_PARTS = ("bright", "transmi", "phasecontrast", "brightfield", "dodt")


def _transmitted(channel) -> bool:
    name = "".join(ch for ch in str(getattr(channel, "name", None) or "").lower()
                   if ch.isalnum())
    return bool(name) and (name in TRANSMITTED_NAMES
                           or any(part in name for part in TRANSMITTED_PARTS))


def _emission_nm(channel) -> Optional[float]:
    """The channel's emission wavelength in nm: the file's, else its dye's
    (``DYE_EMISSION_NM``, by the channel's name), else None."""
    q = getattr(channel, "emission_wavelength", None)
    if q is not None:
        try:
            return float(q.to("nanometer").value)
        except Exception:                               # noqa: BLE001 - no usable unit
            value = getattr(q, "value", q)
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    name = "".join(ch for ch in str(getattr(channel, "name", None) or "").lower()
                   if ch.isalnum())
    return next((nm for key, nm in DYE_EMISSION_NM if key in name), None) if name else None


def _close(a: str, b: str) -> bool:
    """Two RRGGBB colours a viewer shows nearly alike (each of R, G, B within 0x60)."""
    return all(abs(int(a[i:i + 2], 16) - int(b[i:i + 2], 16)) < 0x60 for i in (0, 2, 4))


#: how many of eubi's defaults ``_distinct_default`` tries for one channel
DEFAULT_TRIES = 64


def _distinct_default(used: set, start: int) -> tuple:
    """``(colour, next start)``: the first of eubi's defaults from *start* on that is not
    close to a colour in *used*; when none of the next ``DEFAULT_TRIES`` is (many
    channels, the spectrum taken), the one of them farthest from the used colours, so
    the search always ends."""
    from ome_zarr_pyramid.core.pyramid import auto_channel_color

    def distance(color):
        return min((max(abs(int(color[i:i + 2], 16) - int(u[i:i + 2], 16)) for i in (0, 2, 4))
                    for u in used), default=255)

    candidates = [auto_channel_color(k) for k in range(start, start + DEFAULT_TRIES)]
    for offset, color in enumerate(candidates):
        if not any(_close(color, u) for u in used):
            return color, start + offset + 1
    best = max(range(len(candidates)), key=lambda j: (distance(candidates[j]), -j))
    return candidates[best], start + best + 1


def fill_channel_colors(pyr, image):
    """Colours for the channels the file gives none (ozp would write them white, so a
    multichannel image showed all grey): the colour of the channel's emission
    wavelength (``_emission_nm``: the file's, else its dye's by name;
    ``wavelength_color``), else eubi's distinct defaults (red, green, blue, magenta,
    cyan, yellow, white, then generated: ozp's ``auto_channel_color``), skipping
    colours close to one another channel already has; a transmitted-light channel
    (``_transmitted``: Brightfield, DIC, phase, ...) white. A colour two or more channels share is a
    reader's default (the older readers give every channel white), not the file's
    choice: those channels count as having none. One channel stays as it is. Colours
    the file gives are kept; the job's channel colours are applied after and win."""
    axes = pyr.meta.axis_order
    count = pyr.base_array.shape[axes.index("c")] if "c" in axes else 1
    if count < 2:
        return pyr
    described = list(getattr(image.metadata, "channels", None) or [])
    if len(described) != count:
        described = [None] * count
    given = [str(getattr(ch, "color", None) or "").lstrip("#").upper()[:6] or None
             for ch in described]
    shared = {c for c in given if c and given.count(c) > 1}
    given = [None if c in shared else c for c in given]
    missing = [i for i, color in enumerate(given) if not color]
    if not missing:
        return pyr
    used = {c for c in given if c}
    colors, k = {}, 0
    for i in missing:
        if described[i] is not None and _transmitted(described[i]):
            colors[i] = {"color": "FFFFFF"}
            continue
        nm = _emission_nm(described[i]) if described[i] is not None else None
        color = wavelength_color(nm) if nm is not None else None
        if color is None or color in used:
            color, k = _distinct_default(used, k)
        used.add(color)
        colors[i] = {"color": color}
    message = (f"channels {missing} have no colour in the file: given "
               f"{[colors[i]['color'] for i in missing]}")
    logger.log(logging.DEBUG if message in _COLOUR_NOTICES else logging.INFO, message)
    _COLOUR_NOTICES.add(message)
    return pyr.set_channels(colors)


def harmonise_length_units(pyr):
    """One length unit for z, y and x, and seconds for t: a file that states its z step
    in nanometres and its pixel size in micrometres (an Olympus OIB) is written with
    every length in x's unit (else the first one found); a time step in milliseconds
    (Micro-Manager's Interval_ms) in seconds, as eubi always wrote it. Scales and
    translations of every level are converted. Unchanged when nothing differs."""
    from micro_reader import Quantity
    meta = pyr.meta
    axes = meta.axis_order
    # every route's units by their NGFF names: um beside micrometer is one unit
    spelled = {ax: unit_spelled(unit) for ax, unit in zip(axes, meta.unit_list) if unit}
    respelled = {ax: unit for ax, unit in spelled.items()
                 if unit != dict(zip(axes, meta.unit_list))[ax]}
    if respelled:
        pyr.update_units(**respelled)
    units = dict(zip(axes, meta.unit_list))
    lengths = {ax: units[ax] for ax in "zyx" if ax in units and units[ax]}
    factors = {}
    if len(set(lengths.values())) > 1:
        target = lengths.get("x") or next(iter(lengths.values()))
        factors = {ax: Quantity(1.0, unit).to(target).value
                   for ax, unit in lengths.items() if unit != target}
    else:
        target = next(iter(lengths.values()), None)
    seconds = {}
    if units.get("t") and units["t"] != "second":
        try:
            factors["t"] = Quantity(1.0, units["t"]).to("second").value
            seconds = {"t": "second"}
        except (KeyError, ValueError):          # no time unit micro-reader converts
            pass
    if not factors:
        return pyr
    paths = meta.resolution_paths
    base = dict(zip(axes, (float(s) for s in meta.get_scale(paths[0]))))
    pyr.update_scales(**{ax: base[ax] * f for ax, f in factors.items()})
    for path in paths:
        translation = meta.get_translation(path)
        if translation:
            translation = [float(v) * factors.get(ax, 1.0) for ax, v in zip(axes, translation)]
            meta.update_translation(path, translation)
    pyr.update_units(**{ax: target for ax in factors if ax != "t"}, **seconds)
    logger.info(f"units {sorted({units[ax] for ax in factors})} converted: lengths in "
                f"{target}, time in seconds")
    return pyr


def apply_axis_metadata(pyr, job, scales_too: bool = True):
    """Scale and unit overrides: the config's values, a batch table row's (job.extra)
    winning. Unset ones keep what the file says. Kept resolution levels take the unit
    overrides only, as in 0.1.x (its store_existing_pyramid had no scales)."""
    from eubi_bridge.conversion.conversion_worker import AXIS_PARAM_MAP, _axis_metadata_kwargs
    given = _axis_metadata_kwargs(job)
    scales, units = {}, {}
    for ax in pyr.meta.axis_order:
        names = AXIS_PARAM_MAP.get(ax)
        if names is None:
            continue
        for name, out in ((names[2], scales), (names[4], units)):
            if name is not None and name in given and not is_na(given[name]):
                out[ax] = given[name]
    if scales and scales_too:
        pyr.update_scales(**{ax: float(v) for ax, v in scales.items()})
    if units:
        pyr.update_units(**{ax: unit_spelled(u) for ax, u in units.items()})
    return pyr


#: a slide's associated images, by the role micro-reader names them with (a fixed word, not
#: a free name): appended to their store, so they are told from the scans at a glance
#: (Bugra, 2026-11-04, review cycle 1 N-08: Image_V4.1_BF_scene0.zarr was the label photo)
SLIDE_ROLES = ("label", "macro", "overview", "thumbnail", "map", "preview")


def _slide_role(entry) -> Optional[str]:
    """The role of a file's associated image (``_scene0_label``), when the file gives several
    images; None for a scan or a file of one image."""
    if getattr(entry, "name_scene", None) is None:
        return None
    name = str(getattr(getattr(entry, "image", None), "name", "") or "").strip().lower()
    return name if name in SLIDE_ROLES else None


def unit_spelled(unit: str) -> str:
    """*unit* as OME-Zarr names it (``um`` is ``micrometer``); one micro-reader does not know
    stays as given."""
    try:
        from micro_reader._metadata import unit_name
    except ImportError:                         # a micro-reader before 0.4.0
        return unit
    return unit_name(unit) or unit


def channel_overrides(labels, colors, count: int, where) -> dict:
    """``set_channels`` overrides from eubi-bridge's channel options (``"0,DAPI;1,GFP"``;
    colour names or hex): a channel out of range is skipped with a warning, '' and
    'auto' leave it. Conversions and metadata updates parse them alike."""
    from eubi_bridge.utils.metadata_utils import ChannelMap, ChannelParser
    parse = ChannelParser(None)._parse_indexed_string
    labels, colors = parse(labels or ""), parse(colors or "")
    names = ChannelMap()
    overrides = {}
    for idx in sorted(set(labels) | set(colors)):
        if not 0 <= idx < count:
            logger.warning(f"Channel {idx} out of range [0:{count - 1}] for {where}, skipping")
            continue
        fields = {}
        if labels.get(idx, "") not in ("", "auto"):
            fields["label"] = labels[idx]
        if colors.get(idx, "") not in ("", "auto"):
            fields["color"] = names[colors[idx]] or colors[idx]
        if fields:
            overrides[idx] = fields
    return overrides


def apply_channels(pyr, job):
    """Channel labels and colours from the job (``channel_overrides``)."""
    meta = job.metadata
    axes = pyr.meta.axis_order
    count = pyr.base_array.shape[axes.index("c")] if "c" in axes else 1
    overrides = channel_overrides(job.extra.get("channel_labels", meta.channel_labels),
                                  job.extra.get("channel_colors", meta.channel_colors),
                                  count, job.input_path)
    return pyr.set_channels(overrides) if overrides else pyr


def apply_squeeze_and_crop(pyr, job):
    """``squeeze`` (size-1 axes but y and x), then the crop ranges (``"start,stop"``,
    stop excluded) on the axes that remain."""
    from eubi_bridge.conversion.conversion_worker import _extract_cropping_slices
    conv = job.conversion
    if conv.squeeze:
        pyr = pyr.squeeze()
    ranges = _extract_cropping_slices({
        'time_range': conv.time_range, 'channel_range': conv.channel_range,
        'z_range': conv.z_range, 'y_range': conv.y_range, 'x_range': conv.x_range})
    axes = pyr.meta.axis_order
    crop = {key[0]: slice(*value) for key, value in ranges.items() if key[0] in axes}
    return pyr.isel(**crop) if crop else pyr


def apply_downscale(pyr, job):
    """The downscale plan (computed when written): factors per axis, level count or
    smallest size, method, and the smart (isotropic) first-level factors."""
    from eubi_bridge.conversion.conversion_worker import (parse_scale_factors,
                                                          parse_smart_scale_factors)
    ds = job.downscale
    shim = _shim(pyr)
    return pyr.downscale(scale_factor=tuple(parse_scale_factors(shim, job)),
                         n_layers=ds.n_layers, min_dimension_size=ds.min_dimension_size,
                         smart_scale_factor=parse_smart_scale_factors(shim, job),
                         downscale_method=ds.downscale_method)


def acquisition_metadata(entry, pyr, job, origin: dict) -> Optional[dict]:
    """0.1.x's build_acquisition_metadata (conversion_worker): what NGFF has no
    field for (wavelengths, other index values), plus, when one acquisition is split
    into several outputs, where this output came from."""
    flag = getattr(job.conversion, "export_acquisition_metadata", None)
    extras = dict(getattr(pyr, "acquisition", None) or {})
    base = os.path.basename(entry.series_path)
    is_split = (entry.tile is not None or bool(origin)
                or any(m in base for m in ("_view", "_illu", "_tile", "_scene"))
                or getattr(entry, "other_index", False))
    if flag is False:
        return None
    if flag is None and not is_split:
        return extras or None
    meta = dict(extras)
    # both names, for several releases (plan 8.32): series_index is the name from 0.3.0
    meta["series_index"] = entry.scene
    meta["scene_index"] = entry.scene
    if entry.tile is not None:
        meta["tile_index"] = entry.tile
    for key, pattern in (("view_index", r"_view(\d+)"), ("illumination_index", r"_illu(\d+)")):
        found = re.search(pattern, base)
        if found:
            meta[key] = int(found.group(1))
    if origin:
        unit = entry.units.get("x", "micrometer")
        meta["origin_um" if unit in ("micrometer", "µm", "um") else f"origin_{unit}"] = dict(origin)
    # the file's name only: a store is shared, and a full path gives away the user's folders
    meta["source_path"] = os.path.basename(str(job.input_path or "").rstrip("/\\"))
    return meta or None


def ome_xml(pyr, dtype, acquisition: Optional[dict] = None) -> str:
    """The small OME-XML eubi-bridge saves beside an output (0.1.x's ArrayManager.save_omexml):
    shape, axes, pixel sizes and units, dtype, channel names and wavelengths of what is
    written (*acquisition*, else the pyramid's: ``channel_wavelengths``, one per channel). An axis
    without a unit has no physical size: it is left out, not given as 1 µm or 1 s. So is one
    whose unit OME has no name for, with a warning."""
    from eubi_bridge.core.data_manager import PFFImageMeta, abbreviate_units, create_ome_xml
    meta = pyr.meta
    axes = meta.axis_order
    scales = dict(zip(axes, meta.get_scale(meta.resolution_paths[0])))
    units = {ax: unit_spelled(u) for ax, u in zip(axes, meta.unit_list) if u}
    for ax, unit in list(units.items()):
        if abbreviate_units(unit) == "Unknown":
            logger.warning(f"Axis {ax}: OME has no unit {unit!r}: the OME-XML leaves its size out.")
            del units[ax]
    channels = (meta.metadata.get("omero") or {}).get("channels") or []
    kwargs = dict(
        image_shape=tuple(int(n) for n in pyr.base_array.shape), axis_order=axes,
        **{f"pixel_size_{ax}": scales.get(ax) if ax in units else None for ax in "tzyx"},
        **{f"unit_{ax}": units.get(ax) for ax in "tzyx"},
        dtype=str(np.dtype(dtype)), image_name=_NAME_SLOT,
        channel_names=[ch.get("label") for ch in channels],
        # each channel's wavelengths (a lambda scan's bands): only the colour and the name
        # carried them (review cycle 1, N-21)
        channel_wavelengths=(acquisition or getattr(pyr, "acquisition", None) or {}).get(
            "channel_wavelengths"))
    # the document without its name is built once for every image that shares it (a
    # plate's 10,000 fields differ in their names only; ome_types takes ~8 ms a document)
    try:
        key = json.dumps(kwargs, sort_keys=True, default=str)
    except (TypeError, ValueError):
        key = None
    document = _OME_XML_MADE.get(key) if key is not None else None
    if document is None:
        document = _make_ome_xml(create_ome_xml, PFFImageMeta, kwargs)
        if key is not None:
            if len(_OME_XML_MADE) >= 256:
                _OME_XML_MADE.clear()
            _OME_XML_MADE[key] = document
    name = xml_escape(str(meta.tag or NAME), {'"': "&quot;"})
    return document.replace(_NAME_SLOT, name)


#: the image name's place in a document built once for several images
_NAME_SLOT = "eubi-image-name-slot-5f1c9a"
#: built documents, by everything but the image name
_OME_XML_MADE: dict = {}


def _make_ome_xml(create_ome_xml, PFFImageMeta, kwargs) -> str:
    ome = create_ome_xml(**kwargs)
    pixels = ome.images[0].pixels
    # one image per document: a fixed id (ome_types counts ids up per process, so the
    # n-th output of a run said "Pixels:n")
    pixels.id = "Pixels:0"
    pixels.model_fields_set.update(
        field for field in PFFImageMeta.essential_omexml_fields - pixels.model_fields_set
        if getattr(pixels, field.removesuffix("_unit"), None) is not None)
    ome.images[0].pixels = pixels
    return ome.to_xml()


# -- one output -----------------------------------------------------------------------

def _write(pyr, output_path: str, job, *, scene_budget_mb: float, region_size_mb: float,
           xml: Optional[str], image_only: bool = False, scenes_at_once: int = 1) -> None:
    """ONE write_pyramid call with the job's storage settings (eubi-bridge decides the
    chunk shape and shards; ozp writes). `scenes_at_once`: writes running beside this
    one that share its threads and memory share (a plate's fields)."""
    from eubi_bridge.conversion.conversion_worker import parse_chunks, parse_shard_coefs
    from eubi_bridge.core.output_store import _chunks, _memory_budget, _ozp_target_args
    from eubi_bridge.utils.optional_deps import dask_config
    conv, clus = job.conversion, job.cluster
    arr = pyr.base_array
    dtype = np.dtype(conv.dtype or arr.dtype)
    shim = _shim(pyr)
    axes = pyr.meta.axis_order
    if job.downscale.keep_existing_resolutions and len(pyr.meta.resolution_paths) > 1:
        # kept levels: each level's own chunk shape (store_existing_pyramid_ozp)
        layers = pyr.layers
        chunks = {i: _chunks(layers[path], axes, conv.auto_chunk, parse_chunks(shim, job),
                             dtype, conv.target_chunk_mb)
                  for i, path in enumerate(pyr.meta.resolution_paths)}
    else:
        chunks = _chunks(arr, axes, conv.auto_chunk, parse_chunks(shim, job),
                         dtype, conv.target_chunk_mb)
    shards = parse_shard_coefs(shim, job)
    target, storage_options = _ozp_target_args(output_path)
    if conv.auto_shard and int(pyr.meta.zarr_format) == 3:
        shards = _auto_shards(arr, axes, chunks[0] if isinstance(chunks, dict) else chunks,
                              dtype, job, target, scene_budget_mb, scenes_at_once,
                              output_path)
    logger.info(f"{output_path}: writing, chunks {chunks}")
    # a dask level (the older readers' bioio / IMS / H5 arrays) is written by dask's own
    # scheduler: no memory budget (dyna refuses one for it), and bioformats_threads caps
    # its threads, as in 0.1.x
    budget = _memory_budget([arr], {"memory_budget_mb": scene_budget_mb})
    dask_kw = ({"num_workers": clus.bioformats_threads}
               if clus.bioformats_threads is not None else {})
    with dask_config(**dask_kw):
        _write_pyramid(pyr, target, storage_options, conv, clus, chunks, shards, dtype, arr,
                       region_size_mb, budget, job, xml, image_only=image_only,
                       scenes_at_once=scenes_at_once)


#: compressors dyna-zarr's own shard writer encodes chunk by chunk (dyna's
#: _shard_assembly_ok): with others a whole shard is assembled in memory
_APPENDABLE_COMPRESSORS = (None, "none", "blosc", "zstd", "gzip")


def _whole_shard_in_memory(arr, conv, target: str) -> Optional[str]:
    """Why the writer would hold a whole shard in memory per thread for this output, or
    None when it appends big shards chunk by chunk (dyna-zarr 0.1.3+: local zarr v3
    with TensorStore, blosc / zstd / gzip / no compression; zarrista with
    zarrista-bounded)."""
    from eubi_bridge.core.output_store import _is_dask
    if "://" in str(target):
        return "an object-store output takes a shard in one piece"
    if _is_dask(arr):
        return "a dask-read source is written one whole shard per thread"
    if conv.compressor not in _APPENDABLE_COMPRESSORS:
        return f"compressor {conv.compressor!r} is encoded one whole shard at a time"
    if conv.io_backend == "zarrista":
        # the module: `from dyna_zarr import io` is the io namespace class, without it
        bounded = getattr(_dyna_io_module(), "_bounded_partial_writes", None)
        if bounded is None or not bounded():
            return "io_backend='zarrista' without zarrista-bounded writes whole shards"
    return None


def _dyna_io_module():
    """The module dyna_zarr.io. `from dyna_zarr import io` gives the `io` namespace class
    the package exports under that name, which lacks module-level helpers such as
    _bounded_partial_writes."""
    import importlib
    return importlib.import_module("dyna_zarr.io")


def _auto_shards(arr, axes, chunks, dtype, job, target, scene_budget_mb, scenes_at_once,
                 output_path) -> tuple:
    """The shard coefficients of ``auto_shard``: about ``target_shard_mb`` per shard
    (array_utils.autocompute_shard_coefs). Where the writer holds a whole shard in memory
    per thread (_whole_shard_in_memory), the target is lowered to the conversion's
    memory share per thread, so the shards fit it."""
    from eubi_bridge.conversion.conversion_worker import _threads_per_scene
    from eubi_bridge.utils.array_utils import autocompute_shard_coefs
    conv = job.conversion
    target_mb = float(conv.target_shard_mb)
    why = _whole_shard_in_memory(arr, conv, target)
    if why is not None and scene_budget_mb:
        threads = max(1, _threads_per_scene(job.cluster) // max(1, int(scenes_at_once or 1)))
        per_thread = float(scene_budget_mb) / threads
        if per_thread < target_mb:
            logger.info(f"{output_path}: shards of about {per_thread:.0f} MB instead of "
                        f"target_shard_mb={target_mb:g}: {why}, and the conversion's "
                        f"memory share is {float(scene_budget_mb):.0f} MB for {threads} "
                        f"thread(s)")
            target_mb = per_thread
    coefs = autocompute_shard_coefs(arr.shape, chunks, axes, target_mb, dtype)
    shard_mb = (float(np.prod([min(c * k, n) for c, k, n in zip(chunks, coefs, arr.shape)],
                              dtype=np.int64)) * np.dtype(dtype).itemsize / 2**20)
    logger.info(f"{output_path}: shards of {coefs} chunks (about {shard_mb:.0f} MB "
                f"uncompressed)")
    return coefs


def _system_for_output(pyr):
    """`pyr` with its coordinate system's axes made the output's own (spatial plan 3.12,
    9.18). The system was filled from the image as the file gave it; squeeze and crop
    can leave the output with fewer axes, and the definition a store of one image
    carries must fit that image. Id, name and estimated stay; an unplaced image is
    returned as it is."""
    import dataclasses

    from ome_zarr_pyramid.core.spatial import (SYSTEMS_KEY, minimal_system, pyramid_system,
                                               system_to_json)
    sid, cs = pyramid_system(pyr)
    if cs is None:
        return pyr
    own = minimal_system(sid, pyr).axes
    if cs.axes is not None and [a.name for a in cs.axes] == [a.name for a in own]:
        return pyr
    return pyr.set_custom_metadata(SYSTEMS_KEY,
                                   [system_to_json(dataclasses.replace(cs, axes=own))])


def _write_pyramid(pyr, target, storage_options, conv, clus, chunks, shards, dtype, arr,
                   region_size_mb, budget, job, xml, image_only=False, scenes_at_once=1):
    from ome_zarr_pyramid import IO

    from eubi_bridge.conversion.conversion_worker import _threads_per_scene, _write_share
    pyr = _system_for_output(pyr)
    at_once = max(1, int(scenes_at_once or 1))
    threads = max(1, _threads_per_scene(clus) // at_once)
    # what conversions of this run that have ended left free goes to the ones still
    # busy: before each pass and during one (dyna-zarr's io.memory_share, 0.1.2+)
    sharing = contextlib.nullcontext()
    share = _write_share(arr, job, os.path.basename(str(target).rstrip("/\\")))
    if share is not None and at_once > 1:
        whole = share

        def share():
            mb, n = whole()
            return mb / at_once, max(1, int(n) // at_once)
    if share is not None and budget is not None:
        from dyna_zarr import io as dyna_io
        if hasattr(dyna_io, "memory_share"):
            scene_now, threads_now = share()
            budget, threads = max(float(budget), scene_now), max(threads, threads_now)
            sharing = dyna_io.memory_share(share)
        else:
            _say_no_sharing()
    # the budget is eubi's own share of the run's memory (core/memory.py), never a number
    # the user gave dyna: one too small for dyna's smallest write warns and writes with it,
    # as scene_mb does below MIN_SCENE_MB (dyna-zarr 0.2.0+ raises otherwise)
    soft = contextlib.nullcontext()
    if budget is not None:
        from dyna_zarr import io as dyna_io
        if hasattr(dyna_io, "soft_memory_budget"):
            soft = dyna_io.soft_memory_budget()
    write = IO().write_pyramid
    if conv.ome_zarr_version == "rfc8" and not image_only:
        # NGFF RFC 8: a collection holding the image (an NGFF 0.5 multiscale) under the
        # output's root; ozp writes the collection document and the image with the same
        # settings (experimental: ozp warns that RFC 8 is a draft)
        from ome_zarr_pyramid import PyramidCollection

        def write(pyr, target, **kwargs):
            PyramidCollection({(("series", 0),): pyr}, name=pyr.meta.tag).write_collection(
                target, **kwargs)
    io_backend = conv.io_backend
    if conv.zip_output != "off" and io_backend == "zarrista":
        _say_zip_backend()
        io_backend = "tensorstore"           # dyna writes a zip through TensorStore only
    with sharing, soft:
        write(
            pyr, target, storage_options=storage_options, overwrite=conv.overwrite,
            max_threads=threads, region_size_mb=float(region_size_mb),
            memory_budget_mb=budget, io_backend=io_backend,
            chunk_shape=chunks,
            shard_coefficients=tuple(shards) if int(pyr.meta.zarr_format) == 3 else None,
            compressor=conv.compressor, compressor_params=conv.compressor_params or {},
            dtype=dtype if dtype != np.dtype(arr.dtype) else None,
            windows=WINDOWS[job.metadata.channel_intensity_limits],
            ome_xml=xml)


_said_no_sharing: list = []
_said_zip_backend: list = []


def _say_zip_backend() -> None:
    """Once per process: io_backend='zarrista' does not write zips."""
    if not _said_zip_backend:
        _said_zip_backend.append(True)
        logger.info("io_backend='zarrista' writes OME-Zarr folders; zipped outputs "
                    "(zip_output) are written with TensorStore.")


def _say_no_sharing() -> None:
    """Once per process: the installed dyna-zarr cannot hand on freed memory."""
    if not _said_no_sharing:
        _said_no_sharing.append(True)
        logger.info("Memory freed by conversions that end is not handed to the ones still "
                    "running: that needs dyna-zarr 0.1.2 or later (pip install -U "
                    "dyna-zarr).")


def _prepared(entry, job, output_path: str):
    """``(Pyramid, OME-XML or None)``: the job's settings applied to the entry's Pyramid
    (channels, scales and units, squeeze and crop, downscaling, eubi's own block), ready
    to be written. One image; a plate applies it to every field."""
    from eubi_bridge.core.output_store import _eubi_attrs
    conv = job.conversion
    pyr = harmonise_length_units(entry.pyramid)
    meta = pyr.meta
    entry.units = {ax: u for ax, u in zip(meta.axis_order, meta.unit_list) if u}
    origin = _origin(entry.image, entry.units)
    # keep_existing_resolutions with stored levels: written as they are, as the old
    # path's store_existing_pyramid did: no squeeze / crop, no scale overrides, no
    # downscaling, no acquisition split info, chunks computed per level
    keep = job.downscale.keep_existing_resolutions and len(meta.resolution_paths) > 1
    if job.downscale.keep_existing_resolutions and not keep:
        logger.info(f"keep_existing_resolutions is set but no existing multiscale "
                    f"pyramid was found for {output_path}; rebuilding pyramid normally")
    acquisition = None if keep else acquisition_metadata(entry, pyr, job, origin)

    if not getattr(entry, "rgb_named", False):     # joined parts are named already
        pyr = apply_rgb_channels(pyr, entry.image)
    pyr = apply_axis_metadata(pyr, job, scales_too=not keep)
    pyr = apply_channels(pyr, job)
    if not keep:
        pyr = apply_squeeze_and_crop(pyr, job)
    dtype = np.dtype(conv.dtype or pyr.base_array.dtype)
    xml = ome_xml(pyr, dtype, acquisition) if conv.save_omexml else None
    if not keep:
        pyr = apply_downscale(pyr, job)
        pyr = carry_foreign_transforms(pyr, getattr(entry, "foreign_source", None), output_path)
    pyr.meta.set_custom("eubi_bridge", _eubi_attrs(acquisition))
    return pyr, xml


def _warn_dtype(job, entries) -> None:
    """Values outside a narrower type's range are clipped: a user asking for uint8 on 16-bit
    data gets a white image otherwise, without a word."""
    wanted = job.conversion.dtype
    source = next((e.pyramid.base_array.dtype for e in entries
                   if getattr(e, "pyramid", None) is not None), None)
    if wanted in (None, "", "auto") or source is None:
        return
    if not np.can_cast(source, wanted, "safe"):
        logger.warning(f"{os.path.basename(str(job.input_path))}: --dtype {wanted} cannot hold "
                       f"{source}: values outside its range are clipped, not rescaled.")


def _warn_ragged(job, entries) -> None:
    """A ragged image (a channel with fewer planes than the others) is padded with zeros in
    its output: an array has one shape."""
    ragged = sum(bool(getattr(getattr(e, "image", None), "is_ragged", False)) for e in entries)
    if ragged:
        logger.warning(f"{os.path.basename(str(job.input_path))}: {ragged} output(s) have channels "
                       "with fewer planes than the others: the missing planes are written as zeros.")


def _warn_uncalibrated(job, entries) -> None:
    """A loud line for an input without calibration: its outputs have scale 1 and no unit
    on those axes, unless the job gives a size."""
    given = {ax for ax, name in zip("tzyx", ("time", "z", "y", "x"))
             if getattr(job.metadata, f"{name}_scale", None) is not None}
    per_image = []                                 # (entry, its axes without a size)
    for entry in entries:
        meta = getattr(getattr(entry, "pyramid", None), "meta", None)
        if meta is None:
            continue
        shape = entry.pyramid.base_array.shape
        axes = {ax for ax, unit, n in zip(meta.axis_order, meta.unit_list, shape)
                if ax != "c" and not unit and (n > 1 or ax in "yx") and ax not in given}
        per_image.append((entry, sorted(axes, key="tzyx".index)))
    lacking = [(entry, axes) for entry, axes in per_image if axes]
    if lacking:
        names = {"t": "time", "z": "z", "y": "y", "x": "x"}
        source = str(job.input_path)
        left = sorted({ax for _, axes in lacking for ax in axes}, key="tzyx".index)
        if len(lacking) == len(per_image):
            options = ", ".join(f"--{names[ax]}_scale and --{names[ax]}_unit" for ax in left)
            logger.warning(f"NOT CALIBRATED: no physical size found in "
                           f"{os.path.basename(source)} for axes {', '.join(left)}. They "
                           f"are written with no unit (scale 1, or the file's relative sizes). "
                           f"Give the sizes with {options}.")
        else:
            # some images of the file only (a slide's macro photo, a CQ1 title image): the
            # size options would overwrite the others' recorded sizes (review cycle 2, R2-15)
            def image_name(entry):
                image = getattr(entry, "image", None)
                return (getattr(image, "name", None) or getattr(entry, "basename", None)
                        or "image")
            shown = "; ".join(f"{image_name(e)!r}: {', '.join(axes)}" for e, axes in lacking[:6])
            more = f"; and {len(lacking) - 6} more" if len(lacking) > 6 else ""
            logger.warning(f"NOT CALIBRATED: {len(lacking)} of the {len(per_image)} images of "
                           f"{source} {'has' if len(lacking) == 1 else 'have'} no physical size on some axes ({shown}{more}); "
                           f"those axes are written with no unit. The other images carry their "
                           f"sizes: the size options would set every image of the file.")
    _warn_mixed_units(job, entries)


def _warn_mixed_units(job, entries) -> None:
    """A size given without its unit while another spatial axis has one (review cycle 1,
    N-26): `--y_scale 0.1 --x_scale 0.1 --x_unit micrometer` wrote y as a relative size,
    no unit, x in micrometres, in silence; almost always a forgotten --y_unit. Written as
    asked (a size without a unit is a relative size), with a line naming the fix."""
    names = {"z": "z", "y": "y", "x": "x"}

    def given(name):
        value = getattr(job.metadata, name, None)
        return None if value in (None, "", "default") else value

    for entry in entries[:1]:
        meta = getattr(getattr(entry, "pyramid", None), "meta", None)
        if meta is None:
            continue
        source = dict(zip(meta.axis_order, meta.unit_list))
        final = {ax: given(f"{names[ax]}_unit") or source.get(ax)
                 for ax in names if ax in source}
        unitless = [ax for ax in final if not final[ax]
                    and given(f"{names[ax]}_scale") is not None]
        with_unit = {ax: u for ax, u in final.items() if u}
        if unitless and with_unit:
            ax, unit = next(iter(with_unit.items()))
            fix = " ".join(f"--{names[a]}_unit {unit}" for a in unitless)
            logger.warning(f"{os.path.basename(str(job.input_path))}: a size is given for "
                           f"{', '.join(unitless)} but no unit, while {ax} is in {unit}: "
                           f"{', '.join(unitless)} written as a relative size, no unit. If "
                           f"{'they are' if len(unitless) > 1 else 'it is'} in {unit} too, "
                           f"add {fix}.")


async def _convert_entry(entry, output_path: str, job, sem: asyncio.Semaphore,
                         stop: Optional[list] = None) -> None:
    """One output: the job's settings applied to the entry's Pyramid, then written.
    *stop*: the file's first ``ReaderCapabilityError``, when one output hit a codec the
    install lacks: the outputs after it are not tried (they would fail the same way)."""
    try:
        await _convert_one(entry, output_path, job, sem, stop)
    except Exception as exc:
        if stop is not None and _capability_gap(exc):
            gap = ReaderCapabilityError(f"{job.input_path}: {exc}")
            stop.append(gap)
            raise gap from exc
        raise


async def _convert_one(entry, output_path: str, job, sem: asyncio.Semaphore, stop) -> None:
    from eubi_bridge.conversion.conversion_worker import (_memory_plan_for,
                                                          _warn_unused_writer_settings)
    from eubi_bridge.core.output_store import store_exists
    async with sem:
        if stop:
            raise stop[0]
        conv = job.conversion
        if not conv.overwrite and store_exists(output_path):
            raise FileExistsError(
                f"Output already exists: '{output_path}'. Refusing to convert "
                f"with overwrite=False — the existing dataset was left untouched. "
                f"Enable overwrite to replace it, or choose a different output.")
        pyr, xml = _prepared(entry, job, output_path)
        scene_budget_mb, region_size_mb = _memory_plan_for(pyr.base_array, job)
        _warn_unused_writer_settings(job.cluster)
        with _replaced_on_success(output_path, conv.overwrite) as target:
            await asyncio.to_thread(_write, pyr, target, job,
                                    scene_budget_mb=scene_budget_mb,
                                    region_size_mb=region_size_mb, xml=xml)


async def convert(job) -> None:
    """Convert the job: every output it asks for, one ``write_pyramid`` call each."""
    from eubi_bridge.conversion.conversion_worker import (_convert_safely,
                                                          _generate_output_path,
                                                          _report_failures)
    try:
        f, entries, reader = await asyncio.to_thread(_load_input_collection, job)
    except Exception as exc:
        said = job.extra.get("micro_reader_said")
        if said is None or type(exc).__name__ == "NeedsFullEubiBridge" \
                or isinstance(exc, InputError):         # the user's choice: said as itself
            raise
        # the older readers' failure is seldom the reason: micro-reader named it
        raise RuntimeError(f"{os.path.basename(str(job.input_path))} cannot be converted. "
                           f"micro-reader: {said}. The older readers then failed with "
                           f"{type(exc).__name__}: {str(exc)[:200]}") from None
    _warn_uncalibrated(job, entries)
    _warn_ragged(job, entries)
    _warn_dtype(job, entries)
    logger.info(f"{job.input_path}: {len(entries)} output(s), read by {reader}")
    _retired_settings(job)
    if entries and getattr(entries[0], "plate", False):
        try:
            outputs = _plate_outputs(f, job)
            results = await asyncio.gather(
                *[_convert_safely(_convert_plate(f, job, plate, out), out)
                  for plate, out in outputs], return_exceptions=True)
        finally:
            f.close()
        _report_failures(results, job)
        return
    try:
        sem = asyncio.Semaphore(job.cluster.max_concurrent_scenes)
        stop: list = []                          # a capability the install lacks: see _convert_entry
        tasks = []
        for entry in entries:
            out = _generate_output_path(job.output_path, entry.series_path,
                                        entry.name_scene, entry.name_tile,
                                        resolved_basename=entry.basename,
                                        zip_output=job.conversion.zip_output)
            role = _slide_role(entry)
            if role:
                out = with_output_suffix(f"{strip_output_suffix(out)}_{role}",
                                         job.conversion.zip_output)
            tasks.append(asyncio.create_task(
                _convert_safely(_convert_entry(entry, out, job, sem, stop), out)))
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        f.close()
    _report_failures(results, job)               # the count: the outputs asked for

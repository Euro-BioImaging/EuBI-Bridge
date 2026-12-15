"""Metadata commands on the conversion path of eubi-bridge 0.2.0 (roadmap step 4).

- ``update_store``: ``update_pixel_meta`` / ``update_channel_meta`` on one OME-Zarr, as
  ONE ``ome_zarr_pyramid.IO().update_metadata`` call: the store is read by ozp, its
  scales, units, channels and windows edited, and only the metadata (and the OME-XML)
  written back. No Java VM, so the updates run on threads.
- ``write_metadata``: that call, the one writer of a stored image's metadata (the GUI's
  Inspect page and plane server write through it too).
- ``read_metadata``: ``show_pixel_meta`` for a file, as the conversion would write it:
  the file opened like a conversion opens it (micro-reader, else the older readers;
  ``pyramid_path._open_input``) and the image turned into a ``Pyramid`` by
  ``from_image``, without reading pixels. Labels and colours are the ones a conversion
  writes.
- ``read_ome_zarr``: ``show_pixel_meta`` for an OME-Zarr, read through microgate (MG5; a
  remote store by ozp until microgate reads remote stores).

The channel windows of an update (``channel_intensity_limits``): not given (``"keep"``)
leaves them (Bugra, 2026-10-16: also for ``update_channel_meta``, whose 0.1.x default
reset them), ``"from_dtype"`` the dtype's full range, ``"from_array"`` each
channel's minimum / maximum of level 0, ``"auto"`` the 0.1 / 99.9 percentiles of the
coarsest level, as for conversions (decision 'Windows for `auto`').
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Optional

from eubi_bridge.core.config_models import CHANNEL_WINDOWS
from eubi_bridge.utils.errors import InputError
from eubi_bridge.utils.logging_config import get_logger

logger = get_logger(__name__)

#: an update's channel_intensity_limits -> ozp's update_metadata(windows=...): a
#: conversion's (config_models.CHANNEL_WINDOWS), and "keep"
UPDATE_WINDOWS = {"keep": "keep", **CHANNEL_WINDOWS}
#: the scale / unit options of an update, per axis
_SCALES = {"t": "time_scale", "c": "channel_scale", "z": "z_scale", "y": "y_scale",
           "x": "x_scale"}
_UNITS = {"t": "time_unit", "z": "z_unit", "y": "y_unit", "x": "x_unit"}


# -- updates ---------------------------------------------------------------------------

def _check_updatable(input_path) -> None:
    """Refuse what cannot be edited in place: a zipped OME-Zarr, a path that is no
    OME-Zarr, an NGFF RFC 8 store."""
    from eubi_bridge.core.output_store import is_zip_output
    from eubi_bridge.utils.path_utils import is_zarr_group

    if is_zip_output(input_path):
        raise InputError(f"{os.path.basename(str(input_path))} is a zipped OME-Zarr, which "
                         f"cannot be changed in place. Convert it again with the new values, "
                         f"or unzip it, update the folder and zip it again "
                         f"(zarr-zip --rename-folder).")
    if not is_zarr_group(str(input_path)):
        raise ValueError(f"Metadata update only works with OME-Zarr datasets: {input_path}")
    if _attrs(input_path).get("type"):
        raise InputError(f"{os.path.basename(str(input_path))} is an NGFF RFC 8 store: its "
                         f"metadata cannot be updated yet. Convert it again with the values, "
                         f"or write it as OME-Zarr 0.5.")


def write_metadata(input_path: str, *, scales: Optional[dict] = None,
                   units: Optional[dict] = None, channels: Optional[dict] = None,
                   windows: str = "keep", save_omexml: bool = True):
    """The one writer of an existing OME-Zarr's metadata. ``update_store`` (the CLI, the
    Python API and update tables) and the GUI's Inspect page and plane server all end
    here, so every edit gets the same checks and the same OME-XML.

    *scales* and *units* are ``{axis: value}`` (a size above 0; a unit OME-Zarr knows, of
    the axis' kind: ``units.given_unit``), *channels* ``{index: {label, color, active,
    window}}`` and *windows* ozp's mode for the rest (``UPDATE_WINDOWS``' values). The
    OME-XML is written again from the updated image unless *save_omexml* is false. A
    plate: every field, the last one's Pyramid returned. Returns the updated Pyramid."""
    from ome_zarr_pyramid import IO

    from eubi_bridge.conversion.pyramid_path import ome_xml
    from eubi_bridge.core.config_models import parse_scale
    from eubi_bridge.core.output_store import _ozp_target_args
    from eubi_bridge.core.units import axis_kind, given_unit

    _check_updatable(input_path)
    if _is_plate(input_path):
        return [write_metadata(field, scales=scales, units=units, channels=channels,
                               windows=windows, save_omexml=save_omexml)
                for field in _plate_fields(input_path)][-1]
    scales = {ax: parse_scale(v, f"{ax} scale") for ax, v in (scales or {}).items()
              if v is not None}
    # an axis without a physical unit (channels) takes none: a unit sent for it is left
    # out, as ozp always did (the Inspect page and /update_scales send one per axis)
    units = {ax: given_unit(u, ax) for ax, u in (units or {}).items()
             if axis_kind(ax) is not None}
    units = {ax: u for ax, u in units.items() if u is not None}

    def xml(pyr):
        return ome_xml(pyr, pyr.base_array.dtype)

    target, storage_options = _ozp_target_args(str(input_path))
    return IO().update_metadata(target, scales=scales or None, units=units or None,
                                channels=channels or None, windows=windows,
                                ome_xml=xml if save_omexml else None,
                                storage_options=storage_options)


def update_store(input_path: str, kwargs: dict):
    """Edit one OME-Zarr's metadata in place from eubi-bridge's settings (see the module
    docstring); the pixels are never touched, so conversion settings that change them
    (squeeze, crop, dtype) do not apply. Written by ``write_metadata``. A plate: every
    field, the last one's Pyramid returned. Returns the updated Pyramid."""
    from ome_zarr_pyramid import IO

    from eubi_bridge.conversion.pyramid_path import channel_overrides
    from eubi_bridge.core.config_models import MetadataUpdateConfig
    from eubi_bridge.core.output_store import _ozp_target_args

    _check_updatable(input_path)
    if _is_plate(input_path):
        return [update_store(field, kwargs) for field in _plate_fields(input_path)][-1]
    cfg = MetadataUpdateConfig(**kwargs)
    limits = kwargs.get("channel_intensity_limits") or "keep"
    if limits not in UPDATE_WINDOWS:
        raise ValueError(f"channel_intensity_limits={limits!r}: one of "
                         f"{sorted(set(UPDATE_WINDOWS) - {'keep'})}")
    target, storage_options = _ozp_target_args(str(input_path))
    current = IO().read_pyramid(target, include_labels=False, storage_options=storage_options)
    axes = current.meta.axis_order
    scales = {ax: getattr(cfg, name) for ax, name in _SCALES.items()
              if ax in axes and getattr(cfg, name) is not None}
    units = {ax: getattr(cfg, name) for ax, name in _UNITS.items()
             if ax in axes and getattr(cfg, name) is not None}
    count = current.base_array.shape[axes.index("c")] if "c" in axes else 1
    channels = channel_overrides(kwargs.get("channel_labels"), kwargs.get("channel_colors"),
                                 count, input_path)
    return write_metadata(input_path, scales=scales, units=units, channels=channels,
                          windows=UPDATE_WINDOWS[limits], save_omexml=cfg.save_omexml)


# -- reading metadata ------------------------------------------------------------------

def _summary(pyr, path: str, series) -> dict:
    """What show_pixel_meta prints, from a Pyramid."""
    import numpy as np
    meta = pyr.meta
    axes = meta.axis_order
    base = pyr.base_array
    channels = (meta.metadata.get("omero") or {}).get("channels") or []
    return {
        "status": "success",
        "input_path": str(path),
        "series": series,
        "axes": axes,
        "shape": dict(zip(axes, (int(n) for n in base.shape))),
        "scale": dict(zip(axes, (float(s) for s in meta.get_scale(meta.resolution_paths[0])))),
        "units": {ax: u for ax, u in zip(axes, meta.unit_list) if u},
        "dtype": str(np.dtype(getattr(base.dtype, "numpy_dtype", base.dtype))),
        "channels": [{"label": ch.get("label"), "color": ch.get("color")} for ch in channels],
        "ndim": len(axes),
    }


def read_ome_zarr(path: str) -> dict:
    """show_pixel_meta's summary of an OME-Zarr, read through microgate (no pixels): a
    plate by its first field."""
    from eubi_bridge.core import store_facts
    try:
        facts = store_facts.read(str(path))
        if facts.kind == "plate":
            logger.info(f"{path}: a plate; its first field is shown")
        return _summary_of_facts(facts, path)
    except Exception as exc:                            # noqa: BLE001 - shown per file
        logger.error(f"Failed to read OME-Zarr metadata from {path}: {exc}")
        return {"status": "error", "input_path": str(path), "error": str(exc)}


def _summary_of_facts(facts, path: str) -> dict:
    """What show_pixel_meta prints, from an OME-Zarr's facts (store_facts)."""
    axes = facts.axes
    base = facts.levels[0]
    scale = base.scale if base.scale is not None else [1.0] * len(axes)
    return {
        "status": "success",
        "input_path": str(path),
        "series": 0,
        "axes": axes,
        "shape": dict(zip(axes, (int(n) for n in base.shape))),
        "scale": dict(zip(axes, (float(s) for s in scale))),
        "units": {ax: u for ax, u in zip(axes, facts.units) if u},
        "dtype": base.dtype,
        "channels": [{"label": label, "color": color} for label, color in facts.channels],
        "ndim": len(axes),
    }


def _attrs(path) -> dict:
    """The NGFF attributes of the local group at *path*; {} for none."""
    for name, inner in ((".zattrs", False), ("zarr.json", True)):
        try:
            with open(os.path.join(str(path), name), encoding="utf-8") as fh:
                attrs = json.load(fh)
        except (OSError, ValueError):
            continue
        return attrs.get("attributes", {}).get("ome", {}) if inner else attrs
    return {}


def _is_plate(path: str) -> bool:
    """Whether the local store at *path* declares a plate (a remote one is read as an image
    first, as before)."""
    return "plate" in _attrs(path)


def _plate_fields(path) -> list:
    """The image groups of the local plate store at *path*: every field of every well."""
    fields = []
    for well in _attrs(path)["plate"]["wells"]:
        where = os.path.join(str(path), well["path"])
        fields += [os.path.join(where, image["path"]) for image in _attrs(where)["well"]["images"]]
    return fields


def _scenes(series, count: int) -> list:
    if series in (None, "all"):
        return list(range(count)) if series == "all" else [0]
    if isinstance(series, str) and "," in series:
        return [int(v) for v in series.split(",")]
    if isinstance(series, (list, tuple)):
        return [int(v) for v in series]
    return [int(series)]


def read_metadata(input_path: str, kwargs: dict):
    """show_pixel_meta's summary of a file as a conversion would write it: one dict, or
    a list of dicts (one per series) when several series are asked for."""
    from ome_zarr_pyramid import PyramidCollection

    from eubi_bridge.conversion.pyramid_path import (NAME, SERIES, _open_input,
                                                     apply_rgb_channels)
    from eubi_bridge.core.config_models import ConversionJob
    from eubi_bridge.core.micro_source import MicroReaderVersionError
    from eubi_bridge.core.output_store import _ozp_version
    from eubi_bridge.utils.path_utils import is_zarr_group

    path = str(input_path)
    if is_zarr_group(path):
        return read_ome_zarr(path)
    series = kwargs.get("series", 0)
    try:
        job = ConversionJob.from_kwargs(input_path=path, output_path="", kwargs=kwargs)
        f, _ = _open_input(job)
        try:
            if any(SERIES not in k for k in f.indices):
                # a plate: images by well and field, not by series; the first stands for it
                image = f.image(tuple(f.indices[0].items()))
                logger.info(f"{path}: a plate of {len(f.indices)} images; the first is shown")
                pyr = PyramidCollection.from_file(
                    SimpleNamespace(images=[image], path=path), name=NAME,
                    version=_ozp_version(job.conversion.zarr_format, job.conversion.ome_zarr_version),
                    resolutions="base")[tuple(f.indices[0].items())]
                return _summary(apply_rgb_channels(pyr, image), path, 0)
            values = sorted({k[SERIES] for k in f.indices})
            wanted = [s for s in _scenes(series, len(values)) if 0 <= s < len(values)]
            if not wanted:
                raise ValueError(f"no series {series!r}: the file has {len(values)} "
                                 f"(0..{len(values) - 1})")
            version = _ozp_version(job.conversion.zarr_format, job.conversion.ome_zarr_version)
            out = []
            for scene in wanted:
                index = min((k for k in f.indices if k[SERIES] == values[scene]),
                            key=lambda k: tuple(k.values()))
                image = f.image(tuple(index.items()))
                pyr = PyramidCollection.from_file(
                    SimpleNamespace(images=[image], path=path), version=version, name=NAME,
                    resolutions="base")[tuple(index.items())]
                pyr = apply_rgb_channels(pyr, image)
                shown = path if len(wanted) == 1 else f"{path} [series {scene}]"
                out.append(_summary(pyr, shown, scene))
        finally:
            f.close()
        return out[0] if len(out) == 1 else out
    except MicroReaderVersionError:                     # the install, not this file: as itself
        raise
    except Exception as exc:                            # noqa: BLE001 - shown per file
        logger.error(f"[MetadataReader] Error reading {path}: {exc}")
        return {"status": "error", "input_path": path, "error": str(exc)}

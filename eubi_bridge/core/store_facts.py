"""What eubi shows about an OME-Zarr store, read through microgate (Workplan MG5).

The Inspect page's Metadata tab and ``show_pixel_meta`` read a store's model from
microgate's Python binding (``microgate_rs``): its NGFF and zarr versions, its axes and
units, and per level the shape, chunks, shards, element type, compression, scale and
translation. microgate reads NGFF 0.4, 0.5 and 0.6 alike, folders and zips, plates
(their first field) and groups, so the page no longer reads a store three ways (the
picture through micro-glancer, the levels through ome-zarr-pyramid's Python, the pixel
sizes from JSON parsed here).

A remote store (``https://``, ``s3://``) is still read by ome-zarr-pyramid's Python
(:func:`facts_of_pyramid`) until microgate reads remote stores (Workplan E11).
"""
from __future__ import annotations

from dataclasses import dataclass, field

REMOTE = ("https://", "http://", "s3://", "gs://")

#: codecs that do not compress (the summary looks past them)
_PASSTHROUGH = {"bytes", "transpose", "crc32c", "zstd_checksum", "endian"}


@dataclass
class LevelFacts:
    path: str
    shape: list
    dtype: str
    #: what is decoded at once (a shard's inner chunk, else the chunk); [] when unknown
    chunks: list = field(default_factory=list)
    #: the shard's shape, or None without sharding
    shards: list | None = None
    #: {"name": ..., "params": {...}} (see :func:`compressor_summary`)
    compressor: dict = field(default_factory=lambda: {"name": "none", "params": {}})
    scale: list | None = None
    translation: list | None = None


@dataclass
class StoreFacts:
    path: str
    version: str
    zarr_format: int | str
    #: the axes' names, in order ("tczyx")
    axes: str
    #: per axis, its unit or None
    units: list
    levels: list
    #: per channel, (label, colour)
    channels: list = field(default_factory=list)
    #: "image", "plate" (its first field is described) or "group" (its first member)
    kind: str = "image"

    def pixel_sizes(self) -> list[dict]:
        """The first level's pixel size and unit per axis, as the page's table holds them."""
        scale = self.levels[0].scale if self.levels else None
        scale = scale if scale is not None else [1.0] * len(self.axes)
        return [{"axis": a, "value": float(s), "unit": u}
                for a, s, u in zip(self.axes, scale, self.units)]


def compressor_summary(metadata: dict) -> dict:
    """``{"name", "params"}`` of the first codec that compresses, from an array's
    metadata as stored: Zarr v3 ``codecs`` (inside a sharding codec too) or v2
    ``compressor``; ``{"name": "none", "params": {}}`` when nothing compresses."""
    def from_dict(d):
        name = d.get("name") or d.get("id") or "unknown"
        if "configuration" in d:
            params = dict(d.get("configuration") or {})
        else:
            params = {k: v for k, v in d.items() if k not in ("id", "name")}
        return {"name": name, "params": params}

    def search(codecs):
        for d in codecs or []:
            name = d.get("name") or d.get("id") or ""
            if name == "sharding_indexed":
                found = search((d.get("configuration") or {}).get("codecs", []))
                if found:
                    return found
            elif name and name not in _PASSTHROUGH:
                return from_dict(d)
        return None

    if "codecs" in metadata:                            # Zarr v3
        return search(metadata["codecs"]) or {"name": "none", "params": {}}
    compressor = metadata.get("compressor")             # Zarr v2
    return from_dict(compressor) if compressor else {"name": "none", "params": {}}


def read_store(path: str) -> StoreFacts:
    """The facts of the OME-Zarr at `path` (a folder or a zip), read by microgate. A
    plate is described by its first field, a group by its first member."""
    import microgate_rs as mg

    ds = mg.open(str(path))
    if len(ds) == 0:
        raise ValueError(f"{path}: no image in it")
    im = ds[0]
    levels = []
    for lv in im.levels:
        st = lv.storage or {}
        levels.append(LevelFacts(
            path=lv.path, shape=list(lv.shape), dtype=lv.dtype,
            chunks=list(st.get("chunks") or ()),
            shards=list(st["shards"]) if st.get("shards") else None,
            compressor=compressor_summary(st.get("metadata") or {}),
            scale=list(lv.scale) if lv.scale is not None else None,
            translation=list(lv.translation),
        ))
    first = im.levels[0].storage or {}
    return StoreFacts(
        path=str(path), version=im.version, zarr_format=first.get("zarr_format", "?"),
        axes="".join(im.dims), units=[a.unit for a in im.axes], levels=levels,
        channels=[(c.label, c.color) for c in im.channels],
        kind=ds.kind,
    )


def facts_of_pyramid(pyr, path: str) -> StoreFacts:
    """The same facts from an ome-zarr-pyramid ``Pyramid`` (a remote store, which
    microgate does not read yet)."""
    meta = pyr.meta
    levels = []
    for lp in meta.resolution_paths:
        layer = pyr.layers.get(lp)
        if layer is None:
            continue
        try:
            scale = [float(s) for s in meta.get_scale(lp)]
        except Exception:  # noqa: BLE001 (shown as unknown)
            scale = None
        try:
            t = meta.get_translation(lp)
            translation = [float(v) for v in t] if t is not None else None
        except Exception:  # noqa: BLE001
            translation = None
        shards = getattr(layer, "shards", None)
        levels.append(LevelFacts(
            path=str(lp), shape=list(layer.shape), dtype=str(layer.dtype),
            chunks=list(getattr(layer, "chunks", None) or ()),
            shards=list(shards) if shards else None,
            compressor=_layer_compressor(layer), scale=scale, translation=translation,
        ))
    try:
        omero = meta.omero
    except Exception:  # noqa: BLE001 (ozp raises without an omero block)
        omero = None
    chans = omero.get("channels", []) if isinstance(omero, dict) else []
    return StoreFacts(
        path=str(path), version=str(getattr(meta, "version", "?")),
        zarr_format=getattr(meta, "zarr_format", "?"), axes=str(meta.axis_order),
        units=list(meta.unit_list), levels=levels,
        channels=[(c.get("label"), c.get("color")) for c in chans],
    )


def _layer_compressor(layer) -> dict:
    """A zarr-python array's compression, from its metadata as stored."""
    try:
        return compressor_summary(layer.metadata.to_dict())
    except Exception:  # noqa: BLE001
        return {"name": "unknown", "params": {}}


def read(path: str) -> StoreFacts:
    """:func:`read_store` for a local store, :func:`facts_of_pyramid` for a remote one."""
    if str(path).startswith(REMOTE):
        from ome_zarr_pyramid import IO

        from eubi_bridge.core.output_store import _ozp_target_args
        target, storage_options = _ozp_target_args(str(path))
        pyr = IO().read_pyramid(target, include_labels=False, storage_options=storage_options)
        return facts_of_pyramid(pyr, path)
    return read_store(path)

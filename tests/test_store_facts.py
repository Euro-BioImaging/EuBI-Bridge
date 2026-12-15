"""What the Inspect page and show_pixel_meta show about an OME-Zarr, read through
microgate (Workplan MG5): the same values eubi read through ome-zarr-pyramid's Python,
on NGFF 0.4, 0.5 and 0.6 stores, zips, plates, and the codec set-ups eubi writes."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("microgate_rs")
ozp = pytest.importorskip("ome_zarr_pyramid")
zarr = pytest.importorskip("zarr")

from eubi_bridge.core import store_facts  # noqa: E402

_SERVER = Path(__file__).resolve().parents[1] / "eubi_bridge" / "qt_gui" / "server"

DATA = (np.arange(2 * 6 * 48 * 64) % 4000).astype("u2").reshape(2, 6, 48, 64)


def _write(path, version, data=DATA):
    pyr = ozp.Pyramid().from_arrays(
        [data], axis_order="czyx", version=version,
        unit_list=[None, "micrometer", "micrometer", "micrometer"],
        base_scale=[1.0, 0.3, 0.0489, 0.0489]).downscale(n_layers=2, defer=False)
    ozp.IO().write_pyramid(pyr, str(path))
    return str(path)


def _through_ozp(path) -> store_facts.StoreFacts:
    """The facts as eubi read them before MG5: ome-zarr-pyramid's Python."""
    pyr = ozp.IO().read_pyramid(str(path), include_labels=False)
    return store_facts.facts_of_pyramid(pyr, str(path))


def _comparable(f: store_facts.StoreFacts, placed: bool):
    levels = [(lv.path, lv.shape, lv.dtype, lv.chunks, lv.shards, lv.compressor,
               None if placed else lv.scale) for lv in f.levels]
    return (f.version, str(f.zarr_format), f.axes, f.units, levels, f.channels)


@pytest.mark.parametrize("version", ["0.4", "0.5", "0.6"])
def test_a_store_reads_as_ome_zarr_pyramids_python_read_it(tmp_path, version):
    path = _write(tmp_path / f"img_{version}.ome.zarr", version)
    ours = store_facts.read(path)
    # a 0.6 store's scales sit inside its coordinate systems: compared by pixel size
    assert _comparable(ours, version == "0.6") == _comparable(_through_ozp(path), version == "0.6")
    assert [(e["axis"], e["value"], e["unit"]) for e in ours.pixel_sizes()] == [
        ("c", 1.0, None), ("z", 0.3, "micrometer"),
        ("y", 0.0489, "micrometer"), ("x", 0.0489, "micrometer")]
    assert ours.kind == "image"


@pytest.mark.parametrize("name, version", [("img.ome.zarr.zip", "0.4"), ("img.ozx", "0.5")])
def test_a_zip_reads_as_its_folder(tmp_path, name, version):
    folder = _write(tmp_path / "img.ome.zarr", version)
    zipped = _write(tmp_path / name, version)
    a, b = store_facts.read(folder), store_facts.read(zipped)
    assert _comparable(a, False) == _comparable(b, False)


def test_a_plate_is_shown_by_its_first_field(tmp_path):
    plate = tmp_path / "plate.ome.zarr"
    for well, fields in (("A/1", 2), ("A/2", 1)):
        for f in range(fields):
            _write(plate / well / str(f), "0.5", DATA + f)
        (plate / well / "zarr.json").write_text(json.dumps({
            "zarr_format": 3, "node_type": "group", "attributes": {"ome": {
                "version": "0.5", "well": {"images": [{"path": str(f)} for f in range(fields)]}}}}))
    for g in (plate / "A",):
        (g / "zarr.json").write_text(json.dumps(
            {"zarr_format": 3, "node_type": "group", "attributes": {}}))
    (plate / "zarr.json").write_text(json.dumps({
        "zarr_format": 3, "node_type": "group", "attributes": {"ome": {"version": "0.5", "plate": {
            "rows": [{"name": "A"}], "columns": [{"name": "1"}, {"name": "2"}],
            "wells": [{"path": "A/1", "rowIndex": 0, "columnIndex": 0},
                      {"path": "A/2", "rowIndex": 0, "columnIndex": 1}]}}}}))
    ours = store_facts.read(str(plate))
    assert ours.kind == "plate"
    assert _comparable(ours, False) == _comparable(_through_ozp(plate / "A" / "1" / "0"), False)

    from eubi_bridge.conversion import metadata_path
    summary = metadata_path.read_ome_zarr(str(plate))
    assert summary["status"] == "success"
    assert (summary["axes"], summary["shape"], summary["dtype"]) == (
        "czyx", dict(zip("czyx", DATA.shape)), "uint16")
    assert summary["scale"] == {"c": 1.0, "z": 0.3, "y": 0.0489, "x": 0.0489}
    assert summary["units"] == {"z": "micrometer", "y": "micrometer", "x": "micrometer"}


@pytest.mark.parametrize("version", ["0.4", "0.5", "0.6"])
def test_show_pixel_meta_summarises_as_before(tmp_path, version):
    """read_ome_zarr's summary (microgate) equals the one ozp's Python gave."""
    from eubi_bridge.conversion import metadata_path
    path = _write(tmp_path / "img.ome.zarr", version)
    ours = metadata_path.read_ome_zarr(path)
    before = metadata_path._summary(ozp.IO().read_pyramid(path, include_labels=False), path, 0)
    assert ours == before


def test_a_missing_store_is_an_error_summary(tmp_path):
    from eubi_bridge.conversion import metadata_path
    out = metadata_path.read_ome_zarr(str(tmp_path / "missing.zarr"))
    assert out["status"] == "error" and "missing.zarr" in out["error"]


# -- compression --------------------------------------------------------------------

def _codec_cases():
    import numcodecs
    from zarr.codecs import BloscCodec, GzipCodec, ZstdCodec
    return {
        "v2 blosc": dict(zarr_format=2, compressors=numcodecs.Blosc(cname="lz4", clevel=5, shuffle=1)),
        "v2 gzip": dict(zarr_format=2, compressors=numcodecs.GZip(level=4)),
        "v2 none": dict(zarr_format=2, compressors=None),
        "v2 zstd": dict(zarr_format=2, compressors=numcodecs.Zstd(level=3)),
        "v3 blosc": dict(zarr_format=3, compressors=BloscCodec(cname="zstd", clevel=5, shuffle="bitshuffle")),
        "v3 zstd": dict(zarr_format=3, compressors=ZstdCodec(level=3)),
        "v3 gzip": dict(zarr_format=3, compressors=GzipCodec(level=4)),
        "v3 none": dict(zarr_format=3, compressors=None),
        "v3 sharded zstd": dict(zarr_format=3, shards=(64, 64), compressors=ZstdCodec(level=5)),
        "v3 sharded blosc": dict(zarr_format=3, shards=(64, 64),
                                 compressors=BloscCodec(cname="lz4", clevel=7, shuffle="shuffle")),
    }


#: where the summary from the stored metadata differs from the one zarr-python's codec
#: objects gave, on purpose: the stored value instead of a default the store does not
#: hold, and "none" for an uncompressed v3 array (it said "unknown")
_CORRECTED = {
    "v2 zstd": {"name": "zstd", "params": {"level": 3}},
    "v3 none": {"name": "none", "params": {}},
}


@pytest.mark.parametrize("case", sorted(_codec_cases()))
def test_compression_and_chunking_as_stored(tmp_path, case):
    kw = _codec_cases()[case]
    data = np.arange(64 * 64, dtype="uint16").reshape(64, 64)
    store = tmp_path / "img.zarr"
    a = zarr.create_array(store=str(store / "0"), shape=data.shape, chunks=(16, 16),
                          dtype="uint16", **kw)
    a[:] = data
    ms = {"axes": [{"name": "y", "type": "space"}, {"name": "x", "type": "space"}],
          "datasets": [{"path": "0", "coordinateTransformations": [
              {"type": "scale", "scale": [1, 1]}]}]}
    if kw["zarr_format"] == 3:
        (store / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group",
            "attributes": {"ome": {"version": "0.5", "multiscales": [ms]}}}))
    else:
        (store / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
        (store / ".zattrs").write_text(json.dumps({"multiscales": [dict(ms, version="0.4")]}))
    level = store_facts.read(str(store)).levels[0]
    a = zarr.open_array(str(store / "0"))
    assert (level.chunks, level.shards) == (list(a.chunks), list(a.shards) if a.shards else None)

    if str(_SERVER) not in sys.path:
        sys.path.insert(0, str(_SERVER))
    from zarr_plane_server import _compressor_info  # type: ignore (zarr-python's objects)
    expected = _CORRECTED.get(case, _compressor_info(a))
    assert level.compressor == expected


def test_compression_summary_of_stored_metadata():
    s = store_facts.compressor_summary
    assert s({"codecs": [{"name": "bytes"}, {"name": "crc32c"}]}) == {"name": "none", "params": {}}
    assert s({"compressor": None}) == {"name": "none", "params": {}}
    assert s({"compressor": {"id": "zlib", "level": 1}}) == {"name": "zlib", "params": {"level": 1}}
    sharded = {"codecs": [{"name": "sharding_indexed", "configuration": {"codecs": [
        {"name": "bytes"}, {"name": "zstd", "configuration": {"level": 2}}]}}]}
    assert s(sharded) == {"name": "zstd", "params": {"level": 2}}


def test_a_remote_path_goes_to_ome_zarr_pyramid(tmp_path, monkeypatch):
    """microgate reads no remote store yet: an https:// path is read by ozp's Python."""
    path = _write(tmp_path / "img.ome.zarr", "0.5")
    seen = {}
    real = ozp.IO

    class FakeIO:
        def read_pyramid(self, target, **kw):
            seen["target"] = target
            return real().read_pyramid(path, include_labels=False)

    monkeypatch.setattr(ozp, "IO", FakeIO)
    facts = store_facts.read("https://example.org/bucket/img.ome.zarr")
    assert seen["target"] == "s3://bucket/img.ome.zarr"
    assert facts.axes == "czyx" and facts.levels[0].shape == list(DATA.shape)
    shutil.rmtree(path)

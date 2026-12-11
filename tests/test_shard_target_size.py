"""Zarr v3 shards sized automatically, near target_shard_mb (default 1024 MB): whole
chunks along z, y and x, never past the image, lowered where a writer holds a whole
shard in memory per thread; the per-axis coefficients count with auto_shard off."""
from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from eubi_bridge.core.config_models import ConversionConfig
from eubi_bridge.utils.array_utils import autocompute_shard_coefs


def _shard_mb(shape, chunks, coefs, dtype) -> float:
    edges = [min(c * k, n) for c, k, n in zip(chunks, coefs, shape)]
    return float(np.prod(edges, dtype=np.int64)) * np.dtype(dtype).itemsize / 2**20


# -- the sizing ------------------------------------------------------------------------

def test_a_time_point_of_a_viventis_stack_is_one_shard():
    """84 x 2294 x 2285 uint16 (~840 MB): the whole time point, though the z chunks
    (2 x 64) reach past the image: only what is in the image counts."""
    shape, chunks = (311, 2, 84, 2294, 2285), (1, 1, 64, 64, 128)
    coefs = autocompute_shard_coefs(shape, chunks, "tczyx", 1024, np.uint16)
    assert coefs[:2] == (1, 1)
    assert [c * k >= n for c, k, n in zip(chunks, coefs, shape)][2:] == [True] * 3
    assert _shard_mb(shape, chunks, coefs, np.uint16) == pytest.approx(840, abs=1)


@pytest.mark.parametrize("shape, chunks, axes, target, dtype", [
    ((1, 1, 2000, 4000, 4000), (1, 1, 64, 64, 128), "tczyx", 1024, np.uint16),
    ((1, 1, 2000, 4000, 4000), (1, 1, 64, 64, 128), "tczyx", 64, np.uint16),
    ((50000, 60000), (1024, 1024), "yx", 1024, np.uint8),
    ((5, 3, 300, 7000, 9000), (1, 1, 32, 256, 256), "tczyx", 300, np.float32),
])
def test_shards_stay_within_the_target_and_grow_evenly(shape, chunks, axes, target, dtype):
    coefs = autocompute_shard_coefs(shape, chunks, axes, target, dtype)
    assert _shard_mb(shape, chunks, coefs, dtype) <= target
    spatial = [i for i, a in enumerate(axes) if a in "zyx"]
    assert all(coefs[i] == 1 for i in range(len(axes)) if i not in spatial)
    # no axis could take one more chunk: the shard is as big as the target allows
    for i in spatial:
        more = list(coefs)
        more[i] += 1
        assert (more[i] > -(-shape[i] // chunks[i])
                or _shard_mb(shape, chunks, more, dtype) > target)
    # even: the edges (in pixels, within the image) differ by about a chunk at most
    edges = [min(chunks[i] * coefs[i], shape[i]) for i in spatial]
    open_edges = [e for e, i in zip(edges, spatial) if e < shape[i]]
    if open_edges:
        assert max(open_edges) - min(open_edges) <= max(chunks[i] for i in spatial)


def test_an_image_smaller_than_the_target_is_one_shard():
    shape, chunks = (1, 3, 40, 300, 200), (1, 1, 40, 96, 96)
    coefs = autocompute_shard_coefs(shape, chunks, "tczyx", 1024, np.uint16)
    assert coefs == (1, 1, 1, 4, 3)


def test_a_target_below_one_chunk_gives_one_chunk_per_shard():
    assert autocompute_shard_coefs((100, 100), (50, 50), "yx", 0.001, np.uint8) == (1, 1)


def test_defaults():
    conv = ConversionConfig()
    assert conv.auto_shard is True and conv.target_shard_mb == 1024
    with pytest.raises(ValueError):
        ConversionConfig(target_shard_mb=0)


# -- lowered where a whole shard is held in memory per thread --------------------------

def _job(**conv):
    defaults = dict(target_shard_mb=1024, compressor="blosc", io_backend="tensorstore")
    return SimpleNamespace(conversion=SimpleNamespace(**{**defaults, **conv}),
                           cluster=SimpleNamespace())


@pytest.fixture
def four_threads(monkeypatch):
    from eubi_bridge.conversion import conversion_worker
    monkeypatch.setattr(conversion_worker, "_threads_per_scene", lambda clus: 4)


def test_an_object_store_output_gets_shards_within_its_memory_share(four_threads, caplog):
    from eubi_bridge.conversion.pyramid_path import _auto_shards
    arr = np.broadcast_to(np.uint16(0), (1, 1, 512, 4096, 4096))    # no memory
    chunks = (1, 1, 64, 64, 128)
    with caplog.at_level(logging.INFO):
        coefs = _auto_shards(arr, "tczyx", chunks, arr.dtype, _job(), "s3://bucket/out.zarr",
                             400.0, 1, "out.zarr")
    assert _shard_mb(arr.shape, chunks, coefs, arr.dtype) <= 100      # 400 MB / 4 threads
    assert "object-store" in caplog.text and "target_shard_mb=1024" in caplog.text


@pytest.mark.parametrize("conv", [{"compressor": "bz2"}, {"io_backend": "zarrista"}])
def test_writes_that_assemble_whole_shards_get_smaller_ones(four_threads, conv, monkeypatch):
    import importlib

    from eubi_bridge.conversion.pyramid_path import _auto_shards
    dyna_io = importlib.import_module("dyna_zarr.io")     # the module, not the io class
    monkeypatch.setattr(dyna_io, "_bounded_partial_writes", lambda: False, raising=False)
    arr = np.broadcast_to(np.uint16(0), (1, 1, 512, 4096, 4096))    # no memory
    chunks = (1, 1, 64, 64, 128)
    coefs = _auto_shards(arr, "tczyx", chunks, arr.dtype, _job(**conv), "/data/out.zarr",
                         400.0, 1, "out.zarr")
    assert _shard_mb(arr.shape, chunks, coefs, arr.dtype) <= 100


def test_zarrista_with_bounded_writes_keeps_the_target(four_threads, monkeypatch):
    """zarrista-bounded appends a shard chunk by chunk, so the target stays (the check
    reads dyna_zarr.io the module: the package's `io` name is a class without it)."""
    import importlib

    from eubi_bridge.conversion.pyramid_path import _auto_shards
    dyna_io = importlib.import_module("dyna_zarr.io")
    monkeypatch.setattr(dyna_io, "_bounded_partial_writes", lambda: True, raising=False)
    arr = np.broadcast_to(np.uint16(0), (1, 1, 512, 4096, 4096))    # no memory
    chunks = (1, 1, 64, 64, 128)
    coefs = _auto_shards(arr, "tczyx", chunks, arr.dtype, _job(io_backend="zarrista"),
                         "/data/out.zarr", 400.0, 1, "out.zarr")
    assert 900 < _shard_mb(arr.shape, chunks, coefs, arr.dtype) <= 1024


def test_a_local_output_keeps_the_target(four_threads):
    from eubi_bridge.conversion.pyramid_path import _auto_shards
    arr = np.broadcast_to(np.uint16(0), (1, 1, 512, 4096, 4096))    # no memory
    chunks = (1, 1, 64, 64, 128)
    coefs = _auto_shards(arr, "tczyx", chunks, arr.dtype, _job(), "/data/out.zarr",
                         400.0, 1, "out.zarr")
    assert 900 < _shard_mb(arr.shape, chunks, coefs, arr.dtype) <= 1024


# -- end to end ------------------------------------------------------------------------

@pytest.fixture
def stack(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    pytest.importorskip("micro_reader")
    pytest.importorskip("ome_zarr_pyramid")
    data = np.random.default_rng(0).integers(0, 4000, (40, 300, 200), dtype=np.uint16)
    path = tmp_path / "stack.tif"
    tifffile.imwrite(str(path), data, imagej=True, metadata={"axes": "ZYX"})
    return path, data


def _convert(src, out, **options):
    import zarr

    from eubi_bridge.conversion import pyramid_path
    from eubi_bridge.core.config_models import ConversionJob
    job = ConversionJob.from_kwargs(str(src), str(out),
                                    {"dtype": None, "ome_zarr_version": "0.5", **options})
    asyncio.run(pyramid_path.convert(job))
    return zarr.open_group(str(out / "stack.ome.zarr"), mode="r")


def test_by_default_a_small_image_is_one_shard(stack, tmp_path):
    src, data = stack
    group = _convert(src, tmp_path / "out")
    arr = group["0"]
    assert all(s >= n for s, n in zip(arr.shards, arr.shape))
    assert all(s % c == 0 for s, c in zip(arr.shards, arr.chunks))
    np.testing.assert_array_equal(arr[:], data)


def test_target_shard_mb_sizes_the_shards(stack, tmp_path):
    src, data = stack
    group = _convert(src, tmp_path / "out", auto_chunk=False, z_chunk=8, y_chunk=64,
                     x_chunk=64, target_shard_mb=0.5)
    arr = group["0"]
    assert _shard_mb(arr.shape, arr.chunks, [s // c for s, c in zip(arr.shards, arr.chunks)],
                     arr.dtype) <= 0.5
    assert arr.shards != arr.chunks                 # more than one chunk per shard
    np.testing.assert_array_equal(arr[:], data)


def test_auto_shard_off_uses_the_coefficients(stack, tmp_path):
    src, data = stack
    group = _convert(src, tmp_path / "out", auto_chunk=False, z_chunk=8, y_chunk=64,
                     x_chunk=64, auto_shard=False, z_shard_coef=2, y_shard_coef=3,
                     x_shard_coef=1)
    arr = group["0"]
    assert tuple(arr.chunks) == (8, 64, 64) and tuple(arr.shards) == (16, 192, 64)
    np.testing.assert_array_equal(arr[:], data)


# -- configs written before auto_shard -------------------------------------------------

def _old_config(tmp_path, **coefs) -> str:
    from eubi_bridge.ebridge import ConfigManager
    path = tmp_path / "cfg" / ".eubi_config.json"
    path.parent.mkdir()
    ConfigManager(str(path)).config                         # writes today's defaults
    old = json.loads(path.read_text())
    for key in ("auto_shard", "target_shard_mb"):           # as 0.4.x wrote it
        old["conversion"].pop(key)
    old["conversion"].update(coefs)
    path.write_text(json.dumps(old))
    return str(path)


def test_an_old_config_at_the_old_defaults_takes_automatic_shards(tmp_path):
    from eubi_bridge.ebridge import ConfigManager
    path = _old_config(tmp_path)
    conv = ConfigManager(path).config["conversion"]
    assert conv["auto_shard"] is True and conv["target_shard_mb"] == 1024
    assert json.loads(open(path).read())["conversion"]["auto_shard"] is True


def test_an_old_config_with_chosen_coefficients_keeps_them(tmp_path, caplog):
    from eubi_bridge.ebridge import ConfigManager
    path = _old_config(tmp_path, y_shard_coef=8, x_shard_coef=8)
    with caplog.at_level(logging.WARNING):
        conv = ConfigManager(path).config["conversion"]
    assert conv["auto_shard"] is False and conv["y_shard_coef"] == 8
    assert "y_shard_coef=8" in caplog.text and "auto_shard" in caplog.text
    # once: the file now says auto_shard, so a later choice of True stays
    conv_file = json.loads(open(path).read())
    conv_file["conversion"]["auto_shard"] = True
    with open(path, "w") as f:
        json.dump(conv_file, f)
    assert ConfigManager(path).config["conversion"]["auto_shard"] is True

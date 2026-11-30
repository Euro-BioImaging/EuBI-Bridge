"""Physical scale overrides accept one notation and refuse everything else loudly.

In 0.1.3 the GUI dropped a scale it could not read as a number (``30 min``, ``0,5``)
without a word, but still applied the unit next to it, so a time step entered as
``30 min`` was written as "1.0 minute". A scale is now digits with '.' as the decimal
point; anything else is an error naming the field, in the GUI, the CLI, the Python API
and conversion tables alike.
"""
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eubi_bridge.core.config_models import (  # noqa: E402
    ConversionJob, MetadataConfig, MetadataUpdateConfig, parse_scale)

ACCEPTED = [("0.26", 0.26), ("1800", 1800.0), ("1000000", 1e6), (".5", 0.5), ("5.", 5.0),
            (" 5 ", 5.0), (0.26, 0.26), (1800, 1800.0), (1e-3, 1e-3)]
#: text, units, commas in either meaning, other separators, other notations, <= 0
REFUSED = ["30 min", "30min", "1800s", "0,5", "1,000,000", "1,5e3", "1 000", "1_000",
           "1e3", "inf", "nan", "-1", "0", "0.0", "abc", "1.2.3", True, float("inf"), -2.0]


@pytest.mark.parametrize("text, value", ACCEPTED)
def test_plain_numbers_are_read(text, value):
    assert parse_scale(text) == pytest.approx(value)


@pytest.mark.parametrize("blank", [None, "", "   ", float("nan")])
def test_blank_means_keep_the_files_value(blank):
    assert parse_scale(blank) is None


@pytest.mark.parametrize("bad", REFUSED)
def test_anything_else_is_an_error_naming_the_field(bad):
    with pytest.raises(ValueError, match="Time scale"):
        parse_scale(bad, "Time scale")


@pytest.mark.parametrize("bad", ["0,5", "1_000", "30 min", "1e3"])
def test_the_config_models_refuse_them(bad):
    with pytest.raises(ValidationError):
        MetadataConfig(time_scale=bad)
    with pytest.raises(ValidationError):
        MetadataUpdateConfig(z_scale=bad)
    assert MetadataConfig(time_scale="1800").time_scale == 1800.0


def test_a_conversion_tables_extra_value_is_checked_too():
    from eubi_bridge.conversion.conversion_worker import _axis_metadata_kwargs
    job = ConversionJob.from_kwargs("/in.tif", "/out", {})
    job.extra["time_scale"] = "0,5"
    with pytest.raises(ValueError, match="time_scale"):
        _axis_metadata_kwargs(job)


def _gui(**scales):
    meta = {"metadataReader": "bfio", "overridePhysicalScale": True,
            "scaleTime": "", "scaleZ": "", "scaleY": "", "scaleX": "",
            "unitTime": "minute", "unitZ": "micrometer",
            "unitY": "micrometer", "unitX": "micrometer"}
    meta.update(scales)
    return {"cluster": {}, "reader": {}, "conversion": {}, "downscaling": {},
            "concatenation": {}, "metadata": meta}


def test_the_gui_refuses_what_it_used_to_drop():
    from eubi_bridge.qt_gui.workers.conversion_worker import (
        _build_kwargs, scale_override_problems)
    cfg = _gui(scaleTime="30 min", scaleZ="0,5", scaleX="0.26")
    problems = scale_override_problems(cfg)
    assert len(problems) == 2
    assert problems[0].startswith("Time scale: '30 min'")
    assert problems[1].startswith("Z scale: '0,5'")
    with pytest.raises(ValueError, match="Time scale"):
        _build_kwargs(cfg)
    kwargs = _build_kwargs(_gui(scaleTime="30", scaleX="0.26"))
    assert (kwargs["time_scale"], kwargs["time_unit"], kwargs["x_scale"]) == (30.0, "minute", 0.26)
    assert scale_override_problems(dict(cfg, metadata=dict(
        cfg["metadata"], overridePhysicalScale=False))) == []      # off: not read at all


def test_saving_a_gui_config_refuses_them():
    from eubi_bridge.qt_gui.server.config_manager import _react_to_config
    with pytest.raises(ValueError, match="X scale"):
        _react_to_config(_gui(scaleX="0,26"))
    assert _react_to_config(_gui(scaleX="0.26"))["metadata"]["x_scale"] == 0.26


def _defaults(**scales):
    """The form as it opens: second and micrometer, override on."""
    cfg = _gui(**scales)
    cfg["metadata"]["unitTime"] = "second"
    return cfg


def test_a_size_takes_the_default_unit_beside_it():
    # issue #82: the default unit was dropped, so a file without units got sizes, no unit
    from eubi_bridge.qt_gui.server.config_manager import _react_to_config
    from eubi_bridge.qt_gui.workers.conversion_worker import _build_kwargs
    cfg = _defaults(scaleTime="2", scaleZ="0.5", scaleY="0.1", scaleX="0.1")
    kwargs = _build_kwargs(cfg)
    assert {k: kwargs[k] for k in ("time_unit", "z_unit", "y_unit", "x_unit")} == {
        "time_unit": "second", "z_unit": "micrometer", "y_unit": "micrometer",
        "x_unit": "micrometer"}
    saved = _react_to_config(cfg)["metadata"]          # the saved config: the same
    assert {k: saved[k] for k in ("time_unit", "x_unit", "x_scale")} == {
        "time_unit": "second", "x_unit": "micrometer", "x_scale": 0.1}


def test_a_default_unit_beside_a_blank_size_keeps_the_files_unit():
    # sending it would relabel the file's own sizes (nanometres as micrometres)
    from eubi_bridge.qt_gui.server.config_manager import _react_to_config
    from eubi_bridge.qt_gui.workers.conversion_worker import _build_kwargs
    cfg = _defaults(scaleX="0.1", scaleY="0.1")                    # z and time blank
    kwargs = _build_kwargs(cfg)
    assert "z_unit" not in kwargs and "time_unit" not in kwargs
    saved = _react_to_config(cfg)["metadata"]
    assert saved["z_unit"] is None and saved["time_unit"] is None
    assert saved["x_unit"] == "micrometer"


def test_a_chosen_unit_goes_without_a_size():
    from eubi_bridge.qt_gui.workers.conversion_worker import _build_kwargs
    cfg = _defaults()
    cfg["metadata"]["unitZ"] = "nanometer"
    kwargs = _build_kwargs(cfg)
    assert kwargs["z_unit"] == "nanometer" and "z_scale" not in kwargs
    assert "x_unit" not in kwargs


def test_nothing_while_the_override_is_off():
    from eubi_bridge.core.config_models import form_scale_overrides
    meta = dict(_defaults(scaleX="0.1")["metadata"], overridePhysicalScale=False)
    assert form_scale_overrides(meta) == {}


def test_a_tiff_without_units_gets_the_forms_units(tmp_path):
    """End to end as in issue #82: a TIFF without metadata, sizes typed in the form with
    its default units, converted with the form's settings."""
    np = pytest.importorskip("numpy")
    tifffile = pytest.importorskip("tifffile")
    zarr = pytest.importorskip("zarr")
    from eubi_bridge.ebridge import EuBIBridge
    from eubi_bridge.qt_gui.workers.conversion_worker import _build_kwargs
    src = tmp_path / "plain.tif"
    tifffile.imwrite(src, np.arange(4 * 32 * 48, dtype=np.uint16).reshape(4, 32, 48),
                     photometric="minisblack", metadata=None)
    cfg = _defaults(scaleZ="0.5", scaleY="0.2", scaleX="0.2")
    cfg["metadata"]["metadataReader"] = "micro"
    kwargs = dict(_build_kwargs(cfg), use_threading=True, verbose=False)
    out = tmp_path / "out"
    EuBIBridge().to_zarr(str(src), str(out), **kwargs)
    store = next(out.glob("*.zarr"))
    attrs = dict(zarr.open_group(str(store), mode="r").attrs)
    multiscales = attrs.get("ome", attrs)["multiscales"][0]
    units = {a["name"]: a.get("unit") for a in multiscales["axes"]}
    assert {ax: units[ax] for ax in "zyx"} == {
        "z": "micrometer", "y": "micrometer", "x": "micrometer"}
    scale = next(t["scale"] for t in multiscales["datasets"][0]["coordinateTransformations"]
                 if t["type"] == "scale")
    assert scale[-3:] == [0.5, 0.2, 0.2]


def test_a_batch_row_from_a_csv_is_checked():
    from eubi_bridge.qt_gui.core.batch import BatchModel
    cfg = {"cluster": {}, "reader": {}, "downscaling": {}, "metadata": {},
           "concatenation": {}, "conversion": {"omeZarrVersion": "0.5"}}
    model = BatchModel()
    model.set_baseline(cfg)
    model.add(cfg, ["a.tif", "b.tif"], "/out")
    model._rows[1]["z_scale"] = "1,000"                       # as a CSV cell holds it
    problems = model.validate()
    assert any(p.startswith("Row 2: Z scale: '1,000'") for p in problems)
    assert not any(p.startswith("Row 1: Z scale") for p in problems)

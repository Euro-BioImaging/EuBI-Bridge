"""Metadata writes have one source of truth, whatever the way in (issue #82 follow-up).

Units: one vocabulary and one check (core/units.py) for the CLI and the Python API, a
config file, a conversion or update table, and the GUI's Convert and Inspect pages; the
GUI's lists and defaults come from the same place. Stored images: one writer
(metadata_path.write_metadata) for update_pixel_meta / update_channel_meta, the Inspect
page and the plane server's /update_scales, so each edit gets the same checks and the
same OME-XML. Channel windows: one table for conversions, updates and the GUI.
"""
import glob
import os
import re
import shutil
import sys
import typing
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

tifffile = pytest.importorskip("tifffile")

from eubi_bridge.core.units import (  # noqa: E402
    FORM_DEFAULT_UNITS, FORM_SPACE_UNITS, FORM_TIME_UNITS, form_units, given_unit)

BAD = "mircometer"


# -- the check ------------------------------------------------------------------------

@pytest.mark.parametrize("unit, axis, name", [
    ("micrometer", "x", "micrometer"), ("um", "x", "micrometer"), ("µm", "z", "micrometer"),
    ("micron", "y", "micrometer"), ("nm", "x", "nanometer"), ("angstrom", "x", "angstrom"),
    ("ms", "t", "millisecond"), ("min", "time", "minute"), ("second", "t", "second")])
def test_a_unit_is_named_as_ome_zarr_names_it(unit, axis, name):
    assert given_unit(unit, axis) == name


@pytest.mark.parametrize("blank", [None, "", "  ", float("nan")])
def test_blank_is_no_unit(blank):
    assert given_unit(blank, "x") is None


def test_an_unknown_unit_is_refused_naming_the_setting():
    with pytest.raises(ValueError, match=f"x_unit: '{BAD}' is not a unit OME-Zarr knows"):
        given_unit(BAD, "x", "x_unit")


@pytest.mark.parametrize("unit, axis", [("second", "x"), ("micrometer", "t"),
                                        ("micrometer", "c")])
def test_a_unit_of_the_wrong_kind_is_refused(unit, axis):
    with pytest.raises(ValueError):
        given_unit(unit, axis)


def test_the_gui_lists_and_defaults_are_ome_zarr_units():
    assert all(given_unit(u, "x") == u for u in FORM_SPACE_UNITS)
    assert all(given_unit(u, "t") == u for u in FORM_TIME_UNITS)
    assert all(FORM_DEFAULT_UNITS[ax] in form_units(ax) for ax in FORM_DEFAULT_UNITS)
    assert form_units("c") == ()


# -- every way in refuses an unknown unit, and takes a spelling ---------------------------

def _gui(**meta):
    form = {"metadataReader": "micro", "overridePhysicalScale": True,
            "scaleTime": "", "scaleZ": "", "scaleY": "", "scaleX": "0.2",
            "unitTime": "second", "unitZ": "micrometer", "unitY": "micrometer",
            "unitX": "micrometer"}
    form.update(meta)
    return {"cluster": {}, "reader": {}, "conversion": {}, "downscaling": {},
            "concatenation": {}, "metadata": form}


def test_the_config_models_check_units():
    from pydantic import ValidationError
    from eubi_bridge.core.config_models import MetadataConfig, MetadataUpdateConfig
    for model in (MetadataConfig, MetadataUpdateConfig):
        with pytest.raises(ValidationError, match="not a unit OME-Zarr knows"):
            model(x_unit=BAD)
        with pytest.raises(ValidationError, match="is a time"):
            model(z_unit="second")
        assert model(x_unit="um").x_unit == "micrometer"


def test_configure_metadata_refuses_it(tmp_path):
    from pydantic import ValidationError
    from eubi_bridge.ebridge import EuBIBridge
    bridge = EuBIBridge(str(tmp_path))
    with pytest.raises(ValidationError):
        bridge.configure.metadata(x_unit=BAD)


def test_a_conversion_tables_row_is_checked():
    from eubi_bridge.conversion.conversion_worker import _axis_metadata_kwargs
    from eubi_bridge.core.config_models import ConversionJob
    job = ConversionJob.from_kwargs("/in.tif", "/out", {})
    job.extra["x_unit"] = BAD
    with pytest.raises(ValueError, match="x_unit"):
        _axis_metadata_kwargs(job)
    job.extra["x_unit"] = "um"
    assert _axis_metadata_kwargs(job)["x_unit"] == "micrometer"


def test_the_gui_form_is_checked_on_run_and_save():
    from eubi_bridge.qt_gui.server.config_manager import _react_to_config
    from eubi_bridge.qt_gui.workers.conversion_worker import _build_kwargs
    with pytest.raises(ValueError, match="X unit"):
        _build_kwargs(_gui(unitX=BAD))
    with pytest.raises(ValueError, match="X unit"):
        _react_to_config(_gui(unitX=BAD))


def _converted(tmp_path, axes="CYX", **kwargs):
    """A small OME-Zarr (2 channels unless *axes* says otherwise), written with its OME-XML."""
    from eubi_bridge.ebridge import EuBIBridge
    shape = (2, 24, 32) if axes == "CYX" else (3, 24, 32)
    src = tmp_path / "in.tif"
    tifffile.imwrite(src, np.zeros(shape, np.uint16), photometric="minisblack",
                     metadata={"axes": axes})
    EuBIBridge(str(tmp_path / "cfg")).to_zarr(str(src), str(tmp_path / "out"),
                                              use_threading=True, verbose=False, **kwargs)
    return glob.glob(str(tmp_path / "out" / "*.zarr"))[0]


def _units(store):
    from ome_zarr_pyramid import IO
    pyr = IO().read_pyramid(store, include_labels=False)
    return dict(zip(pyr.meta.axis_order, pyr.meta.unit_list))


def test_updates_from_the_api_and_a_table_are_checked(tmp_path):
    import pandas as pd
    from eubi_bridge.ebridge import EuBIBridge
    store = _converted(tmp_path)
    bridge = EuBIBridge(str(tmp_path / "cfg"))
    with pytest.raises(Exception, match="not a unit OME-Zarr knows"):
        bridge.update_pixel_meta(store, x_unit=BAD)
    table = tmp_path / "updates.csv"
    pd.DataFrame([{"input_path": store, "x_unit": BAD}]).to_csv(table, index=False)
    with pytest.raises(Exception, match="not a unit OME-Zarr knows"):
        bridge.update_pixel_meta(str(table))
    assert _units(store)["x"] is None                      # nothing written
    bridge.update_pixel_meta(store, x_unit="um")
    assert _units(store)["x"] == "micrometer"


# -- one writer for stored images ---------------------------------------------------------

def _xml_channel_names(store):
    text = open(os.path.join(store, "OME", "METADATA.ome.xml"), encoding="utf-8").read()
    return re.findall(r'<Channel [^>]*?Name="([^"]*)"', text)


def test_the_inspect_pages_channel_edits_reach_the_ome_xml(tmp_path):
    """Before, the page wrote the labels into the NGFF metadata only, and the OME-XML
    kept 'Channel 0' and 'Channel 1'."""
    from eubi_bridge.ebridge import EuBIBridge
    pytest.importorskip("PyQt6")
    store = _converted(tmp_path)
    copy = store + "_api.zarr"
    shutil.copytree(store, copy)
    from eubi_bridge.qt_gui.pages.inspect_page import _update_channels_on_disk
    _update_channels_on_disk(store, [{"label": "DAPI", "color": "#0000FF"},
                                     {"label": "GFP", "color": "#00FF00"}])
    EuBIBridge(str(tmp_path / "cfg")).update_channel_meta(
        copy, channel_labels="0,DAPI;1,GFP", channel_colors="0,0000FF;1,00FF00")
    assert _xml_channel_names(store) == _xml_channel_names(copy) == ["DAPI", "GFP"]


def test_the_inspect_page_and_the_plane_server_check_units(tmp_path):
    pytest.importorskip("PyQt6")
    store = _converted(tmp_path)
    from eubi_bridge.qt_gui.pages.inspect_page import _update_scales_on_disk
    with pytest.raises(ValueError, match="not a unit OME-Zarr knows"):
        _update_scales_on_disk(store, [{"axis": "x", "value": 0.5, "unit": BAD}])
    with pytest.raises(ValueError, match="is a time"):
        _update_scales_on_disk(store, [{"axis": "x", "value": 0.5, "unit": "second"}])
    # a unit for the channel axis is left out, as ozp always did
    _update_scales_on_disk(store, [{"axis": "c", "value": 1.0, "unit": "micrometer"},
                                   {"axis": "x", "value": 0.5, "unit": "nm"}])
    assert _units(store) == {"c": None, "y": None, "x": "nanometer"}


def test_the_inspect_page_shows_no_unit_and_saving_keeps_it(tmp_path):
    """An axis without a unit showed 'micrometer', and saving any size wrote it."""
    from tests.conftest import qt_available
    if not qt_available():
        pytest.skip("PyQt6 unavailable or no usable Qt platform plugin")
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])      # held: a freed app crashes
    from eubi_bridge.qt_gui.pages.inspect_page import _unit_box, _update_scales_on_disk
    box = _unit_box("y", None)
    assert box.currentData() is None and box.currentText() == "(no unit)"
    assert _unit_box("x", "angstrom").currentData() == "angstrom"   # not in the list: shown
    assert _unit_box("t", "minute").currentData() == "minute"
    assert _unit_box("c", None) is None
    store = _converted(tmp_path)
    _update_scales_on_disk(store, [{"axis": "y", "value": 2.0, "unit": box.currentData()}])
    assert _units(store)["y"] is None
    del app


def test_an_inspect_size_that_is_not_a_number_is_refused():
    from eubi_bridge.core.config_models import parse_scale
    with pytest.raises(ValueError, match="x size"):
        parse_scale("0,5", "x size")                       # what the page now calls


# -- channel windows: one table -------------------------------------------------------

def test_one_window_table_for_conversions_updates_and_the_gui():
    from eubi_bridge.conversion.metadata_path import UPDATE_WINDOWS
    from eubi_bridge.conversion.pyramid_path import WINDOWS
    from eubi_bridge.core.config_models import (CHANNEL_WINDOWS, FORM_WINDOW_NAMES,
                                                MetadataConfig, form_window_name,
                                                form_window_setting)
    settings = set(typing.get_args(MetadataConfig.model_fields[
        "channel_intensity_limits"].annotation))
    assert WINDOWS is CHANNEL_WINDOWS and set(CHANNEL_WINDOWS) == settings
    assert UPDATE_WINDOWS == {"keep": "keep", **CHANNEL_WINDOWS}
    assert set(FORM_WINDOW_NAMES.values()) == settings
    for setting in settings:                               # the form's name and back
        form = form_window_name(setting)
        assert form_window_setting({"channelIntensityLimits": form}) == setting

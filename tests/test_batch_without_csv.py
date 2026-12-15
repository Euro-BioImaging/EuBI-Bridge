"""A queued batch can run without first being written to a CSV.

Saving a batch is a deliberate act ("keep this for later"), not a step every run
has to perform.  ``BatchModel.to_table()`` produces the same rows ``save()``
writes, and ``take_filepaths`` accepts that table directly, so the queue reaches
``to_zarr`` without touching the filesystem.
"""
from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

from eubi_bridge.utils.table import Table, as_table, read_table
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eubi_bridge.qt_gui.core.batch import BatchModel
from eubi_bridge.utils.path_utils import take_filepaths


def _config(**downscaling):
    cfg = {
        "cluster": {}, "reader": {}, "metadata": {}, "concatenation": {},
        "downscaling": downscaling,
        "conversion": {"dataType": "auto"},
    }
    return cfg


def _model(paths=("/d/a.tif", "/d/b.tif"), **downscaling):
    cfg = _config(**downscaling)
    model = BatchModel()
    model.set_baseline(deepcopy(cfg))
    model.add(cfg, list(paths), "/out")
    return model


class TestPixelReaderPerRow:
    """The pixel reader is chosen per conversion, like the metadata reader:
    a column in the queue table, editable in Edit Cells (it used to be a
    run-level setting, taken from the form for every row).  eubi-bridge-lite
    has one reader: neither column exists there (Bugra, 2026-10-05)."""

    def test_it_is_editable_per_row(self):
        from eubi_bridge.qt_gui.core.batch import spec_for, uneditable_reason
        from eubi_bridge.utils.capabilities import has_bioformats
        if not has_bioformats():
            assert spec_for("pixel_reader") is None and spec_for("metadata_reader") is None
            return
        assert uneditable_reason("pixel_reader") is None
        spec = spec_for("pixel_reader")
        assert spec.kind == "choice" and spec.tab == "Reader"
        assert spec.choices == ("micro", "standard")

    def test_a_row_override_reaches_its_conversion(self):
        from eubi_bridge.utils.capabilities import has_bioformats
        if not has_bioformats():
            pytest.skip("one pixel reader installed (lite): nothing to override")
        model = _model()
        model.update_cells([1], "pixel_reader", "standard")
        assert "pixel_reader" in model.columns()
        table = model.to_table()
        assert table.records()[1]["pixel_reader"] == "standard"
        assert table.records()[0]["pixel_reader"] is None          # the form's value


#: the example column for explicit values: a choice both installations have
#: (config value 'from_dtype')
KEY = "channel_intensity_limits"


class TestExplicitValuesAreShown:
    """A value the user sets appears in its cell even when it equals the
    config (Bugra, 2026-10-05): a chosen value must not look like an
    inherited blank.  Reset is what takes a cell back to blank."""

    def test_setting_the_config_value_shows_it(self):
        model = _model()
        same = model.config_value(KEY)                # 'from_dtype'
        model.update_cells([0], KEY, same)
        assert model.cell(model.rows[0], KEY) == same
        assert model.cell(model.rows[1], KEY) is None  # untouched: inherits
        assert KEY in model.columns()
        assert model.to_table().records()[0][KEY] == same
        model.reset_cells([0], KEY)
        assert model.cell(model.rows[0], KEY) is None
        assert KEY not in model.columns()

    def test_an_added_parameter_is_written_as_shown(self):
        """Edit Cells -> Add parameter -> OK, leaving the value it shows."""
        if not _qt():
            pytest.skip("Qt is not available")
        from eubi_bridge.qt_gui.widgets.batch_cell_editor import BatchCellEditor
        model = _model()
        dlg = BatchCellEditor(model, [0, 1], [KEY], added=[KEY])
        shown = dlg._fields[KEY].value()
        assert dlg.apply() == [KEY]
        assert [model.cell(r, KEY) for r in model.rows] == [shown, shown]

    def test_an_explicit_value_survives_the_csv(self, tmp_path):
        from eubi_bridge.qt_gui.core.batch import BatchModel
        model = _model()
        model.update_cells([0], KEY, model.config_value(KEY))
        back = BatchModel.load(model.save(str(tmp_path / "batch.csv")))
        assert back.cell(back.rows[0], KEY) == "from_dtype"
        assert KEY in back.columns()


def _qt() -> bool:
    from tests.conftest import qt_available
    if not qt_available():
        return False
    global _APP
    from PyQt6.QtWidgets import QApplication
    _APP = QApplication.instance() or QApplication([])
    return True


_APP = None


class TestToTable:
    def test_one_row_per_queued_conversion(self):
        table = _model().to_table()
        assert len(table) == 2
        assert list(table["input_path"]) == ["/d/a.tif", "/d/b.tif"]

    def test_per_row_overrides_are_preserved(self):
        """A path list cannot express this; only a table can."""
        model = _model()
        model.update_cells([0], "dtype", "uint8")
        table = model.to_table()
        assert table.records()[0]["dtype"] == "uint8"
        # An untouched cell is empty (None), which to_zarr discards
        # ("v is not None and v == v").
        assert table.records()[1]["dtype"] is None

    def test_columns_match_the_csv(self, tmp_path):
        model = _model()
        model.update_cells([0], "dtype", "uint8")
        written = read_table(model.save(str(tmp_path / "b.csv")))
        assert list(model.to_table().columns) == list(written.columns)

    def test_auto_sentinel_is_not_collapsed(self):
        """'auto' (compute it) must stay distinct from blank (use the config).

        Resolving the sentinel here would make the two indistinguishable, since
        both would become None.
        """
        model = _model(autoDetectLayers=False, numLayers=5)
        model.update_cells([1], "n_layers", "auto")
        table = model.to_table()
        assert table.records()[0]["n_layers"] is None     # inherit the config's 5
        assert table.records()[1]["n_layers"] == "auto"    # compute it

    def test_paths_stay_absolute(self):
        """Unlike the CSV, an in-memory table has no directory to relativise to."""
        table = _model(paths=["/data/deep/a.tif"]).to_table()
        assert table.records()[0]["input_path"] == "/data/deep/a.tif"

    def test_empty_queue_gives_an_empty_table(self):
        model = BatchModel()
        model.set_baseline(_config())
        assert len(model.to_table()) == 0


class TestTakeFilepathsAcceptsTable:
    def _table(self):
        return as_table([
            {"input_path": "/d/a.tif", "output_path": "/out", "dtype": "uint8"},
            {"input_path": "/d/b.tif", "output_path": "/out", "dtype": None},
        ])

    def test_table_is_used_as_is(self):
        out = take_filepaths(self._table())
        assert list(out["input_path"]) == ["/d/a.tif", "/d/b.tif"]

    def test_per_row_values_win_over_globals(self):
        """The global value fills only the rows that state nothing."""
        out = take_filepaths(self._table(), n_layers=3)
        assert list(out["dtype"]) == ["uint8", None]
        assert list(out["n_layers"]) == [3, 3]

    def test_filters_still_apply(self):
        out = take_filepaths(self._table(), includes="*a.tif")
        assert list(out["input_path"]) == ["/d/a.tif"]

    def test_filepath_column_is_accepted(self):
        table = as_table([{"filepath": "/d/a.tif", "output_path": "/out"}])
        assert "input_path" in take_filepaths(table).columns

    def test_missing_path_column_is_rejected(self):
        with pytest.raises(ValueError):
            take_filepaths(as_table([{"nope": 1}]))

    def test_empty_table_is_rejected(self):
        with pytest.raises(ValueError):
            take_filepaths(Table(columns=["input_path"]))

    def test_the_caller_s_table_is_not_mutated(self):
        table = self._table()
        take_filepaths(table, n_layers=3)
        assert "n_layers" not in table.columns

    def test_table_survives_pickling(self):
        """The GUI hands the table to a worker process."""
        import pickle
        table = self._table()
        assert pickle.loads(pickle.dumps(table)).records() == table.records()


class TestTakeFilepathsAcceptsADataFrame:
    """The Python API took a pandas DataFrame before; it still does, where pandas is
    installed (eubi-bridge itself no longer needs pandas)."""

    def test_a_dataframe_is_a_table(self):
        pd = pytest.importorskip("pandas")
        frame = pd.DataFrame([{"input_path": "/d/a.tif", "output_path": "/out", "dtype": None},
                              {"input_path": "/d/b.tif", "output_path": "/out", "dtype": "uint8"}])
        out = take_filepaths(frame, n_layers=3)
        assert out["input_path"] == ["/d/a.tif", "/d/b.tif"]
        assert out["dtype"] == [None, "uint8"] and out["n_layers"] == [3, 3]


class TestToZarrAcceptsTable:
    def test_output_path_may_be_omitted_for_a_table(self):
        """The rows carry their own output_path, as with a CSV."""
        import inspect
        from eubi_bridge import ebridge
        source = inspect.getsource(ebridge.ConversionManager.to_zarr)
        assert "is_table_object(input_path)" in source

    def test_a_bare_path_still_requires_output_path(self):
        from eubi_bridge.ebridge import EuBIBridge
        with pytest.raises(ValueError, match="output_path is required"):
            EuBIBridge().to_zarr("/some/folder", verbose=False)

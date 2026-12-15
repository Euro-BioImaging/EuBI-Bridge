"""Conversion tables without pandas (Workplan DEP5): eubi_bridge.utils.table.

read_table must give the values pandas gave before (read_csv, then missing cells as
None), so a table means the same after the switch. The golden tests compare both
where pandas is installed (the full eubi-bridge's test environment); the rest runs
everywhere.
"""

import math

import pytest

from eubi_bridge.utils.table import Table, TableFormatError, as_table, is_na, read_table

CASES = {
    "plain": "input_path,output_path\na.tif,out\nb.tif,out\n",
    "na_spellings": ("input_path,x\n" + "".join(
        f"f{i}.tif,{na}\n" for i, na in enumerate(
            ["", "NA", "N/A", "n/a", "NaN", "nan", "-nan", "null", "NULL", "None",
             "#N/A", "<NA>", "1.#IND"]))),
    "ints": "input_path,series_index,n_layers\na.tif,0,3\nb.tif,2,4\n",
    "ints_with_gaps": "input_path,series_index\na.tif,1\nb.tif,\nc.tif,3\n",
    "floats": "input_path,z_scale,y_scale\na.tif,0.5,1e-3\nb.tif,2,.25\n",
    "bools": "input_path,overwrite,squeeze\na.tif,True,false\nb.tif,FALSE,\n",
    "mixed": "input_path,series_index,channel_names\na.tif,\"0,2\",DAPI\nb.tif,1,1\n",
    "quoted": "input_path,note\n\"a, b.tif\",\"say \"\"hi\"\"\"\nc.tif,plain\n",
    "bom": "﻿input_path,output_path\na.tif,out\n",
    "blank_lines": "input_path,x\n\na.tif,1\n\nb.tif,2\n",
    "dup_and_empty_headers": "input_path,x,x,\na.tif,1,2,3\n",
    "short_row": "input_path,x,y\na.tif,1\nb.tif,2,3\n",
    "spaces": "input_path,x\n a.tif , text \nb.tif,  \n",
    "only_header": "input_path,output_path\n",
}


def _python(value):
    """A pandas cell as the Python value it stands for (NumPy scalars unwrapped)."""
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    return None if is_na(value) else value


@pytest.mark.parametrize("name", sorted(CASES))
def test_csv_reads_as_pandas_read_it(name, tmp_path):
    pd = pytest.importorskip("pandas")
    path = tmp_path / f"{name}.csv"
    path.write_text(CASES[name], encoding="utf-8")
    want = pd.read_csv(path)
    want = want.astype(object).where(pd.notna(want), None)
    got = read_table(path)
    assert got.columns == [str(c) for c in want.columns]
    assert len(got) == len(want)
    for got_row, want_row in zip(got.records(), want.to_dict("records")):
        for column in got.columns:
            a, b = got_row[column], _python(want_row[column])
            assert type(a) is type(b) and (a == b or (a != a and b != b)), \
                (name, column, a, b)


def test_csv_values():
    # without pandas too: what the cases above read as
    import io, os, tempfile
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "t.csv")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(CASES["ints_with_gaps"])
    assert read_table(path).column("series_index") == [1.0, None, 3.0]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(CASES["mixed"])
    t = read_table(path)
    assert t.column("series_index") == ["0,2", "1"]
    assert t.column("channel_names") == ["DAPI", "1"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(CASES["bools"])
    t = read_table(path)
    assert t.column("overwrite") == [True, False] and t.column("squeeze") == [False, None]


def test_a_file_that_is_no_table(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("input_path,x\na.tif,1,2,3\n", encoding="utf-8")
    with pytest.raises(TableFormatError):
        read_table(path)
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(TableFormatError):
        read_table(empty)


def test_xlsx_reads_as_pandas_read_it(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    pd = pytest.importorskip("pandas")
    book = openpyxl.Workbook()
    sheet = book.active
    for row in (["input_path", "series_index", "z_scale", "overwrite", "note"],
                ["a.tif", 1, 0.5, True, "NA"],
                ["b.tif", None, 2, False, "text"],
                ["c.tif", 3, None, None, None]):
        sheet.append(row)
    path = tmp_path / "t.xlsx"
    book.save(path)
    want = pd.read_excel(path)
    want = want.astype(object).where(pd.notna(want), None)
    got = read_table(path)
    assert got.columns == list(want.columns)
    for got_row, want_row in zip(got.records(), want.to_dict("records")):
        for column in got.columns:
            a, b = got_row[column], _python(want_row[column])
            assert a == b, (column, a, b)


def test_table_operations():
    t = Table([{"input_path": "a", "x": 1}, {"input_path": "b"}, {"input_path": "c", "x": 3}])
    assert t.columns == ["input_path", "x"] and t.column("x") == [1, None, 3]
    kept = t.select([True, False, True])
    assert kept.index == [0, 2] and kept.column("input_path") == ["a", "c"]
    assert kept.renumbered().index == [0, 1]
    assert [i for i, _ in kept.items()] == [0, 2]
    wider = kept.with_column("y", 5).with_column("x", [7, 8])
    assert wider.columns == ["input_path", "x", "y"] and wider.column("x") == [7, 8]
    assert wider.renamed({"x": "z"}).columns == ["input_path", "z", "y"]
    assert wider.without(["y"]).columns == ["input_path", "x"]
    assert t.column("x") == [1, None, 3]              # nothing changed in place
    assert "x" in t and "q" not in t and not t.empty and Table().empty


def test_a_dataframe_becomes_a_table():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"input_path": ["a", "b"], "x": [1.0, math.nan]}, index=[5, 7])
    t = as_table(frame)
    assert t.index == [5, 7] and t.column("x") == [1.0, None]
    assert t.column("input_path") == ["a", "b"]


def test_is_na():
    import numpy as np
    assert is_na(None) and is_na(math.nan) and is_na(np.float32("nan"))
    assert not is_na(0) and not is_na("") and not is_na("nan") and not is_na([1])

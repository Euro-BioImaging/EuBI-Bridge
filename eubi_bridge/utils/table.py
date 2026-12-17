"""Conversion tables without pandas (Workplan DEP5).

A conversion table is small: one row per input, a few dozen columns at most. This
module holds it as plain rows (:class:`Table`) and reads it from a CSV / TSV / TXT or
Excel file (:func:`read_table`) with the values pandas gave eubi-bridge before:
the same cells count as missing, and a column is typed as a whole, as pandas'
``read_csv`` types it (see :func:`_typed_column`).

A table handed over in memory may still be a pandas DataFrame (the Python API took one
before); :func:`as_table` turns it into a :class:`Table` without importing pandas.
"""

from __future__ import annotations

import csv
import math
import os
import re
from typing import Any, Iterable, Iterator, Optional

#: the cells pandas' read_csv / read_excel read as missing by default (pandas 2.x
#: ``STR_NA_VALUES``); they become None here
NA_STRINGS = frozenset({
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND",
    "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
})
#: pandas' default true / false values
_TRUE = frozenset({"True", "TRUE", "true"})
_FALSE = frozenset({"False", "FALSE", "false"})
_INT = re.compile(r"^\s*[+-]?\d+\s*$")


class TableFormatError(ValueError):
    """A table file that cannot be read as a table (pandas' ParserError before)."""


def is_na(value) -> bool:
    """True for a missing value: None, a NaN float (NumPy's too), or pandas' NA / NaT
    (recognised by type name, so pandas is not imported)."""
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    if type(value).__name__ in ("NAType", "NaTType"):
        return True
    try:                                    # NumPy floating scalars
        import numpy as np
        return isinstance(value, np.floating) and bool(np.isnan(value))
    except ImportError:                     # pragma: no cover - numpy is a dependency
        return False


class Table:
    """Rows of cells under named columns, each row with its index.

    The index is the row's position in the table as first built (0-based), and a row
    keeps it through :meth:`select`, so a message can name the row the user wrote.
    Every row holds every column (None where it has no value). Methods return new
    tables; the rows they hand out are copies.
    """

    def __init__(self, rows: Iterable[dict] = (), columns: Optional[Iterable[str]] = None,
                 index: Optional[Iterable] = None, attrs: Optional[dict] = None):
        rows = [dict(r) for r in rows]
        if columns is None:
            columns = dict.fromkeys(k for r in rows for k in r)
        self.columns = list(columns)
        self._rows = [{c: r.get(c) for c in self.columns} for r in rows]
        self.index = list(range(len(rows))) if index is None else list(index)
        if len(self.index) != len(self._rows):
            raise ValueError(f"{len(self.index)} index values for {len(self._rows)} rows")
        #: anything a step wants to pass along with the table (``table_columns``)
        self.attrs = dict(attrs or {})

    def __len__(self) -> int:
        return len(self._rows)

    def __contains__(self, column) -> bool:
        return column in self.columns

    def __repr__(self) -> str:
        return f"Table({len(self)} rows x {self.columns})"

    @property
    def empty(self) -> bool:
        return not self._rows or not self.columns

    def _new(self, rows, columns=None, index=None) -> "Table":
        return Table(rows, self.columns if columns is None else columns,
                     self.index if index is None else index, self.attrs)

    def copy(self) -> "Table":
        return self._new(self._rows)

    def __getitem__(self, name) -> list:
        """``table[name]``: the cells of one column (:meth:`column`)."""
        return self.column(name)

    def column(self, name) -> list:
        """The cells of one column, in row order."""
        if name not in self.columns:
            raise KeyError(name)
        return [r[name] for r in self._rows]

    def records(self) -> list:
        """Every row as a dict (copies)."""
        return [dict(r) for r in self._rows]

    def items(self) -> Iterator[tuple]:
        """``(index, row)`` for every row (the row a copy)."""
        for i, r in zip(self.index, self._rows):
            yield i, dict(r)

    def first(self) -> dict:
        """The first row (a copy)."""
        return dict(self._rows[0])

    def select(self, keep: Iterable[bool]) -> "Table":
        """The rows for which *keep* is true, with their indices."""
        keep = list(keep)
        if len(keep) != len(self._rows):
            raise ValueError(f"{len(keep)} choices for {len(self._rows)} rows")
        return self._new([r for r, k in zip(self._rows, keep) if k],
                         index=[i for i, k in zip(self.index, keep) if k])

    def with_column(self, name, values) -> "Table":
        """The table with column *name* set to *values* (one per row), or to one value
        for every row when *values* is a string or has no length."""
        if isinstance(values, str) or not hasattr(values, "__len__"):
            values = [values] * len(self._rows)
        values = list(values)
        if len(values) != len(self._rows):
            raise ValueError(f"{len(values)} values for {len(self._rows)} rows")
        columns = self.columns + ([] if name in self.columns else [name])
        return self._new([{**r, name: v} for r, v in zip(self._rows, values)], columns)

    def renamed(self, mapping: dict) -> "Table":
        """The table with columns renamed (*mapping*: old name -> new name)."""
        columns = [mapping.get(c, c) for c in self.columns]
        return self._new([{mapping.get(k, k): v for k, v in r.items()} for r in self._rows],
                         columns)

    def without(self, names: Iterable[str]) -> "Table":
        """The table without the columns *names*."""
        names = set(names)
        return self._new([{k: v for k, v in r.items() if k not in names}
                          for r in self._rows], [c for c in self.columns if c not in names])

    def renumbered(self) -> "Table":
        """The table with its rows indexed 0, 1, ... again."""
        return self._new(self._rows, index=range(len(self._rows)))


def as_table(obj) -> Table:
    """*obj* as a :class:`Table`: a Table as it is; a pandas DataFrame (the Python API
    took one) with its rows and index, its missing cells None; a list of dicts (rows);
    a dict of lists (columns)."""
    if isinstance(obj, Table):
        return obj
    if hasattr(obj, "to_dict") and hasattr(obj, "columns"):      # a pandas DataFrame
        columns = [c for c in obj.columns]
        rows = [{c: (None if is_na(v) else v) for c, v in zip(columns, values)}
                for values in obj.itertuples(index=False, name=None)]
        return Table(rows, columns, index=list(obj.index), attrs=getattr(obj, "attrs", None))
    if isinstance(obj, (list, tuple)) and all(isinstance(r, dict) for r in obj):
        return Table(obj)
    if isinstance(obj, dict) and all(isinstance(v, (list, tuple)) for v in obj.values()):
        lengths = {len(v) for v in obj.values()}
        if len(lengths) > 1:
            raise ValueError(f"columns of different lengths: {sorted(lengths)}")
        n = lengths.pop() if lengths else 0
        return Table([{c: v[i] for c, v in obj.items()} for i in range(n)], list(obj))
    raise TypeError(f"not a table: {type(obj).__name__}")


def is_table_object(obj) -> bool:
    """True for a conversion table held in memory (a Table, or a pandas DataFrame)."""
    return isinstance(obj, Table) or (hasattr(obj, "to_dict") and hasattr(obj, "columns")
                                      and hasattr(obj, "itertuples"))


# ---------------------------------------------------------------------------
# Reading a table file
# ---------------------------------------------------------------------------

def _header(names: list) -> list:
    """Column names as pandas makes them: a blank one ``Unnamed: i``, a repeated one
    ``name.1``, ``name.2``, ..."""
    out, seen = [], {}
    for i, name in enumerate(names):
        name = name if isinstance(name, str) and name != "" else (
            f"Unnamed: {i}" if name is None or name == "" else str(name))
        if name in seen:
            seen[name] += 1
            new = f"{name}.{seen[name]}"
            while new in seen:
                seen[name] += 1
                new = f"{name}.{seen[name]}"
            seen[new] = 0
            name = new
        else:
            seen[name] = 0
        out.append(name)
    return out


def _as_bool(text: str):
    return True if text in _TRUE else False if text in _FALSE else None


def _as_float(text: str):
    if "_" in text:                         # Python reads 1_000, pandas does not
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _typed_column(cells: list) -> list:
    """One column's cells as pandas' read_csv types it: missing cells (NA_STRINGS) are
    None; then, over the cells that are not, all true / false values -> bools, all
    integers -> ints (floats when the column has a missing cell, as pandas makes it
    float64), all numbers -> floats; otherwise the cells stay as they were read.
    Cells that are not strings (Excel's numbers, dates) are kept as they are."""
    values = [None if (c is None or (isinstance(c, str) and c in NA_STRINGS)
                       or (isinstance(c, float) and math.isnan(c))) else c for c in cells]
    given = [v for v in values if v is not None]
    if not given:
        return values
    texts = [v for v in given if isinstance(v, str)]
    others = [v for v in given if not isinstance(v, str)]
    if not texts:                           # Excel: typed already
        if all(isinstance(v, bool) for v in others):
            return values
        if all(isinstance(v, int) and not isinstance(v, bool) for v in others):
            return [None if v is None else (float(v) if None in values else v)
                    for v in values]
        return values
    if not others:
        if all(_as_bool(t) is not None for t in texts):
            return [None if v is None else _as_bool(v) for v in values]
        if all(_INT.match(t) for t in texts):
            missing = None in values
            return [None if v is None else (float(int(v)) if missing else int(v))
                    for v in values]
        floats = [_as_float(t) for t in texts]
        if all(f is not None for f in floats):
            return [None if v is None else _as_float(v) for v in values]
    return values


def _rows_to_table(header: list, body: list, path) -> Table:
    columns = _header(header)
    width = len(columns)
    for n, row in enumerate(body, start=2):
        if len(row) > width:
            raise TableFormatError(f"Error tokenizing data. Expected {width} fields in "
                                   f"line {n}, saw {len(row)}")
    cells = [list(row) + [None] * (width - len(row)) for row in body]
    typed = [_typed_column([row[j] for row in cells]) for j in range(width)]
    rows = [{c: typed[j][i] for j, c in enumerate(columns)} for i in range(len(cells))]
    return Table(rows, columns)


def _read_csv(path) -> Table:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        lines = [row for row in csv.reader(fh) if row]      # blank lines skipped
    if not lines:
        raise TableFormatError("No columns to parse from file")
    return _rows_to_table(lines[0], lines[1:], path)


def _read_excel(path) -> Table:
    if str(path).lower().endswith(".xls"):
        try:
            import xlrd
        except ImportError as exc:
            raise ImportError("Reading an .xls conversion table needs xlrd: "
                              "pip install xlrd (or save the table as .xlsx or .csv)") from exc
        sheet = xlrd.open_workbook(path).sheet_by_index(0)
        lines = [sheet.row_values(i) for i in range(sheet.nrows)]
    else:
        try:
            import openpyxl
        except ImportError as exc:
            raise ImportError("Reading an .xlsx conversion table needs openpyxl: "
                              "pip install openpyxl (or save the table as .csv)") from exc
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            lines = [list(r) for r in book.worksheets[0].iter_rows(values_only=True)]
        finally:
            book.close()
    lines = [r for r in lines if any(c is not None and c != "" for c in r)]
    if not lines:
        raise TableFormatError("No columns to parse from file")
    header = ["" if c is None else str(c) for c in lines[0]]
    while header and header[-1] == "":       # trailing empty columns of a sheet
        header.pop()
    return _rows_to_table(header, [r[:len(header)] for r in lines[1:]], path)


def read_table(path) -> Table:
    """A conversion table file (.csv / .tsv / .txt, comma-separated, or .xls / .xlsx,
    the first sheet), its first row the column names, as pandas read it before: see
    :func:`_typed_column`. Raises TableFormatError for a file that is not a table
    (UnicodeDecodeError for one that is not text)."""
    text = os.fspath(path)
    if text.lower().endswith((".xls", ".xlsx")):
        return _read_excel(text)
    try:
        return _read_csv(text)
    except csv.Error as exc:
        raise TableFormatError(str(exc)) from exc

"""Units: the one place eubi-bridge knows them.

Every unit a user gives (the CLI and the Python API, a config file, a conversion or update
table, the GUI's Convert and Inspect pages) is checked by :func:`given_unit` before it is
written, and every list or default the GUI shows comes from here. The vocabulary is
OME-Zarr's (UDUNITS-2 names), as micro-reader holds it (``micro_reader._metadata``),
with its spellings (``um``, ``µm``, ``micron``, ``ms``, ``min``) taken as the unit they
name.

Units read from an input file are not checked here: a file's own unit that micro-reader
does not know is kept as the file spells it (``pyramid_path.unit_spelled``).
"""
from __future__ import annotations

from typing import Optional

#: the units the GUI offers, smallest first (OME-Zarr's other units are still accepted)
FORM_SPACE_UNITS = ("picometer", "nanometer", "micrometer", "millimeter", "centimeter",
                    "meter", "kilometer")
FORM_TIME_UNITS = ("nanosecond", "microsecond", "millisecond", "second", "minute", "hour")
#: the unit the GUI shows for an axis until another one is chosen
FORM_DEFAULT_UNITS = {"time": "second", "z": "micrometer", "y": "micrometer",
                      "x": "micrometer"}

#: an axis, by any of its names, -> its kind
_KIND = {"t": "time", "time": "time", "z": "space", "y": "space", "x": "space"}


def axis_kind(axis: str) -> Optional[str]:
    """``"time"``, ``"space"``, or None for an axis without a physical unit (channels)."""
    return _KIND.get(str(axis).lower())


def form_units(axis: str) -> tuple:
    """The units the GUI offers for *axis* (empty for a channel axis)."""
    return {"time": FORM_TIME_UNITS, "space": FORM_SPACE_UNITS}.get(axis_kind(axis), ())


def given_unit(unit, axis: Optional[str] = None, setting: Optional[str] = None) -> Optional[str]:
    """A unit a user gives, as OME-Zarr names it; None for none (None, blank, NaN).

    Refused with an error naming *setting*: a unit OME-Zarr does not know (a typo would be
    written into the store as it is, which no viewer reads), and, with *axis*, a time unit
    on a space axis or the reverse, or any unit on a channel axis.
    """
    if unit is None or (isinstance(unit, float) and unit != unit):
        return None
    text = str(unit).strip()
    if not text:
        return None
    # micro-reader is imported here, not with this module: config_models imports this
    # module, and every CLI start loads config_models
    from micro_reader._metadata import SPACE_UNITS, unit_name
    name = setting or (f"{axis} unit" if axis else "unit")
    spelled = unit_name(text)
    if spelled is None:
        raise ValueError(f"{name}: {unit!r} is not a unit OME-Zarr knows. Lengths: "
                         f"{', '.join(FORM_SPACE_UNITS)} (or any other UDUNITS-2 length, "
                         f"also as um, nm, ...); times: {', '.join(FORM_TIME_UNITS)}.")
    if axis is not None:
        kind = axis_kind(axis)
        if kind is None:
            raise ValueError(f"{name}: the {axis} axis has no physical unit, got {unit!r}")
        if (spelled in SPACE_UNITS) != (kind == "space"):
            raise ValueError(f"{name}: {unit!r} is a {'length' if spelled in SPACE_UNITS else 'time'}"
                             f", but {axis} is a {'time' if kind == 'time' else 'space'} axis")
    return spelled

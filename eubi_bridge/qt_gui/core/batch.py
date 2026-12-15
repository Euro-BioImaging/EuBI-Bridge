"""
Batch model: a queue of one-to-one conversions persisted as a CSV table.

A batch is two files side by side:

    batch.csv           one row per input file; sparse per-row overrides
    batch.config.json   snapshot of the global GUI config the rows diff against
                        (``<csv name>.config.json``; until 0.3.2 one shared
                        ``batch_config.json`` per folder, see BatchModel.load)

``eubi to_zarr <batch.csv>`` already understands this format: ``take_filepaths``
reads the table, resolves ``input_path`` / ``output_path`` relative to the CSV's
own directory, and ``ebridge.to_zarr`` merges each row over the global config
(blank cells fall through to the global value).  This module only has to produce
a table that obeys those rules. It adds no new format.

One constraint comes from that CLI path and is enforced here:

* Only scalar values survive a CSV round-trip.  Dicts (``compressor_params``)
  travel as JSON and the crop ranges as ``start,stop``; a setting that fits in no
  cell stays in the snapshot and a row that would need to change one is reported
  via :meth:`BatchModel.add`.

A row is a file plus a selection of its images (``series_index`` and the view and
illumination indices): in a file row the selection narrows the file, in an expanded
row it names one image (:meth:`BatchModel.expand`, decision E-11). A region (the
ranges) belongs to the output image a row writes.
"""
from __future__ import annotations

import csv
import json
import os
from copy import deepcopy
from typing import Any, Iterable, NamedTuple

from eubi_bridge.core.config_models import (
    ConversionConfig, DownscaleConfig, MetadataConfig, parse_scale, INDEX_SAVE_KEEPS,
    INDEX_SAVE_REPLACES, RENAMED_INDEX_SETTINGS, rename_settings, resolve_index_pair,
    series_ui)
from eubi_bridge.qt_gui.workers.conversion_worker import _build_kwargs
from eubi_bridge.utils.capabilities import has_bioformats
from eubi_bridge.utils.path_utils import (
    AGGREGATIVE_GROUP_COLUMN, RANGE_KEYS, WHAT_A_ROW_WRITES,
    concat_without_group_problems, is_blank_cell, range_value,
    resolve_group_ranges, sanitise_group_name)

# Columns that are addressed positionally rather than as parameter overrides.
_PATH_COLUMNS = ("input_path", "output_path")


# ``compressor`` / ``compressor_params`` vary per row: the params dict is written
# as JSON and parsed back by ConversionConfig.  They must always be emitted
# *together* (see _COUPLED_KEYS) because e.g. ``GZip(cname='lz4')`` raises TypeError.
# The crop ranges vary per row too (decision E-10): a "start,stop" cell each.

# Groups of keys that are only meaningful as a set.  If any member differs from
# the baseline, every member is written to the row so they can never desynchronise.
_COUPLED_KEYS: tuple[frozenset[str], ...] = (
    frozenset({"compressor", "compressor_params"}),
)

# Members of a coupled group are stored even when they have no editor of their
# own. compressor_params rides along with compressor and must reach the CSV.
_COUPLED_ALL: frozenset[str] = frozenset().union(*_COUPLED_KEYS)

# Keys derived from another key a row stores: zarr_format follows ome_zarr_version
# (the conversion resolves the pair), so a row changing the version changes it too.
_DERIVED = frozenset({"zarr_format"})

# Coupled members with no editor of their own.  They belong in the CSV but not
# in the queue view, where they would be an uneditable column.
_COUPLED_RIDERS: frozenset[str] = frozenset({"compressor_params"})

# Keys that _build_kwargs() emits only conditionally but whose absence is
# harmless, because another key the row *can* override already governs them.
# ``target_chunk_mb`` is only read when ``auto_chunk`` is true, and ``auto_chunk``
# is itself a per-row override, so inheriting a stale value changes nothing; the
# same holds for ``target_shard_mb`` and ``auto_shard``.
_HARMLESS_WHEN_ABSENT = frozenset({"target_chunk_mb", "target_shard_mb"})

# Parameters that describe the run itself rather than any one conversion.  One
# batch runs in a single process against a single cluster, so these can only ever
# take the baseline's value; offering them per row would be meaningless.
_CLUSTER_KEYS = frozenset({
    "max_processes", "queue_size", "region_size_mb", "max_threads",
    "max_concurrent_downscale_layers", "max_concurrent_scenes",
    "memory_budget", "slurm_worker_memory", "decode_memory", "memory_per_worker",
    "jvm_memory", "bioformats_threads",
    "decode_threads",
    "on_local_cluster", "on_slurm", "slurm_partition", "slurm_account",
    "slurm_time", "slurm_sif_path", "slurm_worker_timeout",
})


def _literal_options(model, field: str) -> tuple[str, ...]:
    """The values a Literal-typed config field accepts.

    Read from the model rather than restated here: a hand-copied list silently
    drifts, and the mismatch only surfaces as a pydantic ValidationError at
    conversion time, long after the user picked the value.
    """
    import typing
    return tuple(typing.get_args(model.model_fields[field].annotation))


class ParamSpec(NamedTuple):
    """How to render an editor for one row-overridable parameter.

    Deliberately UI-toolkit agnostic: the batch model owns the description of
    what a parameter *is*, and the Qt layer decides which widget expresses it.

    *tab* and *group* locate the parameter on the conversion form: the tab it
    lives on, and the group box within that tab (empty when it sits loose on the
    tab).  Both the Edit Cells dialog and the queue table order themselves by the
    declaration order of :data:`_PARAM_SPECS`, so parameters appear where the
    user already expects them rather than alphabetically.
    """

    key: str
    label: str
    kind: str                       # bool | int | float | choice | text
    choices: tuple[str, ...] = ()
    minimum: float = 0
    maximum: float = 1_000_000
    tooltip: str = ""
    tab: str = ""
    group: str = ""
    # Parent parameter this one is subordinate to, and the parent value(s) that
    # make it active.  ``auto_chunk=True`` means the writer computes chunks, so
    # the manual per-axis sizes are inert; the editor greys them out and drops
    # any override, rather than leaving a value that looks applied but is not.
    # ``active_when`` is compared against the parent's value after canonicalising
    # both, so it works for booleans and for choices alike; a tuple lists several
    # values that each make it active (sharding needs a zarr v3 version: '0.5', '0.6',
    # 'rfc8').
    depends_on: str = ""
    active_when: Any = True


#: ``active_when`` for a parameter governed by a free-text parent, where any
#: non-blank value activates it: the concatenation settings mean something only
#: once a row names an aggregative group, whatever that name happens to be.
NON_BLANK = "__non_blank__"


_INDEX_TIP = ("'all', a single index, or a comma-separated list such as '0,2,3'.")
_RANGE_TIP = ("start,stop in level-0 pixels (stop excluded, as a Python slice), "
              "e.g. 0,100. Blank: the config's range, or the whole axis. The region "
              "belongs to the image the row writes: setting one on a row of several "
              "images expands the row first.")

# The parameters an Edit Cells dialog may offer.  Anything absent is either
# cluster-wide (_CLUSTER_KEYS) or has no sensible single-cell editor; those keep
# the baseline value.
#: Bio-Formats installed (the full eubi-bridge); lite offers micro-reader only
_BIOFORMATS = has_bioformats()
#: the reader choices, editable per row only where there is a choice (the full one)
_FULL_ONLY_KEYS = ("force_bioformats", "metadata_reader", "pixel_reader")

_PARAM_SPECS: tuple[ParamSpec, ...] = (
    # ---- Paths ----
    # Editable like any other cell, but with a browse button: these are among
    # the most frequently corrected fields, and retyping a long path by hand is
    # both slow and error prone.  'file' picks an existing input (a directory
    # too, since an OME-Zarr store is one); 'directory' picks the output folder.
    ParamSpec("input_path", "Input path", "file", tab="Paths"),
    ParamSpec("output_path", "Output path", "directory", tab="Paths"),

    # ---- Concatenation tab ----
    # Rows sharing a group become one concatenated output; a blank cell means
    # the row converts on its own.  The remaining settings describe how a group
    # is assembled, so they may differ between groups but must agree within one
    # (enforced by ``resolve_group_concat_params`` when the table is run).
    ParamSpec("aggregative_group", "Aggregative group", "text",
              tooltip="Rows sharing a name are concatenated into one output. "
                      "Leave blank to convert the row on its own. The name is "
                      "prefixed to the output, so prefer short labels such as "
                      "gr1 or A.",
              tab="Concatenation", group="Grouping"),
    ParamSpec("concatenation_axes", "Concat axes", "text",
              tooltip="Axes to concatenate along, e.g. 'z' or 'tz'. Each axis "
                      "needs its matching tag below.",
              tab="Concatenation", group="Grouping",
              depends_on="aggregative_group", active_when=NON_BLANK),
    ParamSpec("time_tag", "Time tag", "text",
              tab="Concatenation", group="Tags",
              depends_on="aggregative_group", active_when=NON_BLANK),
    ParamSpec("channel_tag", "Channel tag", "text",
              tab="Concatenation", group="Tags",
              depends_on="aggregative_group", active_when=NON_BLANK),
    ParamSpec("z_tag", "Z tag", "text",
              tab="Concatenation", group="Tags",
              depends_on="aggregative_group", active_when=NON_BLANK),
    ParamSpec("y_tag", "Y tag", "text",
              tab="Concatenation", group="Tags",
              depends_on="aggregative_group", active_when=NON_BLANK),
    ParamSpec("x_tag", "X tag", "text",
              tab="Concatenation", group="Tags",
              depends_on="aggregative_group", active_when=NON_BLANK),

    # ---- Reader tab ----
    # was scene_index: a 0.2.x batch.csv column of that name loads as this one
    ParamSpec("series_index", "Series index", "text", tooltip=_INDEX_TIP,
              tab="Reader", group="Series"),
    ParamSpec("mosaic_tile_index", "Mosaic tile index", "text",
              tooltip=_INDEX_TIP, tab="Reader", group="Tiles"),
    ParamSpec("as_mosaic", "Read as mosaic", "bool",
              tab="Reader", group="Tiles"),
    # tri-state like export_acquisition_metadata: auto (None) / on / off
    ParamSpec("as_plate", "Write as NGFF plate", "choice", ("auto", "on", "off"),
              tab="Reader", group="Plates",
              tooltip="auto: plate formats and files of two or more wells; "
                      "off: one store per image."),
    ParamSpec("view_index", "View index", "text", tooltip=_INDEX_TIP,
              tab="Reader", group="Views"),
    ParamSpec("concat_views", "Concatenate views", "bool",
              tab="Reader", group="Views"),
    ParamSpec("illumination_index", "Illumination index", "text",
              tooltip=_INDEX_TIP, tab="Reader", group="Illuminations"),
    ParamSpec("concat_illuminations", "Concatenate illuminations", "bool",
              tab="Reader", group="Illuminations"),
    ParamSpec("phase_index", "Phase index", "text", tooltip=_INDEX_TIP,
              tab="Reader", group="Other Indices (Experimental)"),
    ParamSpec("rotation_index", "Rotation index", "text", tooltip=_INDEX_TIP,
              tab="Reader", group="Other Indices (Experimental)"),
    ParamSpec("sample_index", "Sample index", "text", tooltip=_INDEX_TIP,
              tab="Reader", group="Other Indices (Experimental)"),
    # Bio-Formats only in the full eubi-bridge: no column for it in lite
    *([ParamSpec("force_bioformats", "Force Bio-Formats", "bool", tab="Reader")]
      if _BIOFORMATS else []),
    # chosen per conversion, like the metadata reader ('micro' with micro-reader's
    # metadata either way).  Lite has one reader: nothing to choose, no column.
    *([ParamSpec("pixel_reader", "Pixel reader", "choice", ("micro", "standard"),
                 tab="Reader",
                 tooltip="'micro': read the pixels with micro-reader (a file it does "
                         "not read falls back to the standard reader); 'standard': "
                         "the format's usual reader.")]
      if _BIOFORMATS else []),

    # ---- Conversion tab (group order follows the form) ----
    ParamSpec("compressor", "Compressor", "choice",
              ("blosc", "gzip", "zstd", "bz2", "none"),
              tab="Conversion", group="Compression"),
    ParamSpec("auto_chunk", "Auto chunk", "bool",
              tab="Conversion", group="Chunking"),
    ParamSpec("target_chunk_mb", "Target chunk (MB)", "float", minimum=0.001,
              maximum=100_000, tooltip="Only used when Auto chunk is on.",
              tab="Conversion", group="Chunking",
              depends_on="auto_chunk", active_when=True),
    *(ParamSpec(f"{ax}_chunk", f"Chunk {ax}", "int", minimum=1,
                maximum=1_000_000, tooltip="Only used when Auto chunk is off.",
                tab="Conversion", group="Chunking",
                depends_on="auto_chunk", active_when=False)
      for ax in ("time", "channel", "z", "y", "x")),
    ParamSpec("ome_zarr_version", "OME-Zarr version", "choice", ("0.4", "0.5", "0.6", "rfc8"),
              tab="Conversion", group="OME-Zarr Version and Sharding"),
    ParamSpec("zip_output", "Output as", "choice", ("off", "zip", "ozx"),
              tooltip="off: an OME-Zarr folder X.ome.zarr; zip: X.ome.zarr.zip (BioImage "
                      "Archive); ozx: X.ozx (NGFF RFC-9, OME-Zarr 0.5+). Local outputs only.",
              tab="Conversion", group="OME-Zarr Version and Sharding"),
    # Sharding exists only in zarr v3, which OME-Zarr 0.5, 0.6 and RFC 8 select; under
    # 0.4 the writer has no shard concept at all, so the shard settings do nothing.
    # Auto shard sizes the shards (target_shard_mb); the coefficients count without it.
    ParamSpec("auto_shard", "Auto shard", "bool",
              tab="Conversion", group="OME-Zarr Version and Sharding",
              depends_on="ome_zarr_version", active_when=("0.5", "0.6", "rfc8")),
    ParamSpec("target_shard_mb", "Target shard (MB)", "float", minimum=0.001,
              maximum=1_000_000, tooltip="Only used when Auto shard is on.",
              tab="Conversion", group="OME-Zarr Version and Sharding",
              depends_on="auto_shard", active_when=True),
    *(ParamSpec(f"{ax}_shard_coef", f"Shard coef {ax}", "int", minimum=1,
                maximum=1_000, tooltip="Only used when Auto shard is off.",
                tab="Conversion", group="OME-Zarr Version and Sharding",
                depends_on="auto_shard", active_when=False)
      for ax in ("time", "channel", "z", "y", "x")),
    # Loose on the Conversion tab, with no group box on the form either.
    ParamSpec("dtype", "Data type", "choice",
              ("auto", "uint8", "uint16", "uint32", "int8", "int16", "int32",
               "float32", "float64"), tab="Conversion"),
    ParamSpec("overwrite", "Overwrite existing", "bool", tab="Conversion"),
    ParamSpec("squeeze", "Squeeze dimensions", "bool", tab="Conversion"),
    ParamSpec("save_omexml", "Save OME-XML", "bool", tab="Conversion"),
    ParamSpec("override_channel_names", "Override channel names", "bool",
              tab="Conversion"),
    ParamSpec("verbose", "Verbose", "bool", tab="Conversion"),
    # tri-state on the form (auto / on / off); a cell spells it the same way, since
    # a blank cell already means "use the config"
    ParamSpec("export_acquisition_metadata", "Acquisition metadata", "choice",
              ("auto", "on", "off"), tab="Conversion",
              tooltip="auto: on when one acquisition is split into several outputs."),
    ParamSpec("io_backend", "Byte backend", "choice",
              _literal_options(ConversionConfig, "io_backend"),
              tab="Conversion", group="Writer"),
    # the region of the image a row writes (decisions E-10, E-11)
    *(ParamSpec(f"{key}_range", f"{dim} range", "range", tooltip=_RANGE_TIP,
                tab="Conversion", group="Dimension Ranges")
      for key, dim in (("time", "T"), ("channel", "C"), ("z", "Z"), ("y", "Y"),
                       ("x", "X"))),

    # ---- Downscaling tab ----
    # 'auto' is a value the row states, not an absence: it means auto-detect the
    # layer count regardless of the config, whereas a blank cell falls back to
    # the config's setting.  Mirrors the existing dtype='auto' sentinel, which
    # _normalise_row_overrides() converts to None for the CLI.
    ParamSpec("n_layers", "Resolution layers", "auto_int", minimum=1,
              maximum=20,
              tooltip="'auto' detects the layer count; blank uses the config.",
              tab="Downscaling",
              depends_on="keep_existing_resolutions", active_when=False),
    # Only consulted when the layer count is auto-detected: update_downscaler()
    # calls calculate_n_layers(shape, scale_factor, min_dimension_size) solely
    # when n_layers is None/'auto'.
    ParamSpec("min_dimension_size", "Min dimension size", "int", minimum=1,
              maximum=1_000_000, tab="Downscaling",
              depends_on="n_layers", active_when="auto"),
    ParamSpec("downscale_method", "Downscale method", "choice",
              _literal_options(DownscaleConfig, "downscale_method"),
              tab="Downscaling",
              depends_on="keep_existing_resolutions", active_when=False),
    ParamSpec("keep_existing_resolutions", "Keep existing resolutions", "bool",
              tab="Downscaling"),
    ParamSpec("apply_smart_downscaling", "Apply smart downscaling", "bool",
              tab="Downscaling"),
    *(ParamSpec(f"{ax}_scale_factor", f"Scale factor {ax}", "int", minimum=1,
                maximum=1_000,
                tab="Downscaling", group="Scale Factors per Dimension",
                depends_on="keep_existing_resolutions", active_when=False)
      for ax in ("time", "channel", "z", "y", "x")),

    *(ParamSpec(f"{ax}_smart_scale_factor", f"Smart scale {ax}", "int",
                minimum=1, maximum=1_000,
                tooltip="Only used when Apply smart downscaling is on.",
                tab="Downscaling", group="Scale Factors per Dimension",
                depends_on="apply_smart_downscaling", active_when=True)
      for ax in ("time", "z", "y", "x")),

    # ---- Metadata tab ----
    ParamSpec("channel_intensity_limits", "Channel intensity limits", "choice",
              _literal_options(MetadataConfig, "channel_intensity_limits"),
              tab="Metadata"),
    *([ParamSpec("metadata_reader", "Metadata reader", "choice",
                 ("micro", "bfio", "bioio"), tab="Metadata")]
      if _BIOFORMATS else []),                     # lite: one reader, no column
    # Edited as raw text here rather than with a colour picker: a batch row is
    # one cell, and the CLI's own format is the clearest thing to show.
    ParamSpec("channel_colors", "Channel colours", "text", tab="Metadata",
              tooltip="'idx,RRGGBB' pairs separated by ';', e.g. "
                      "'0,FF0000;1,00FF00'.  Channels not listed are "
                      "coloured automatically."),
    # Physical scale overrides. Emitted only when the form enables them, but a
    # row may still carry one, so each needs an editor.
    *(ParamSpec(f"{ax}_scale", f"{ax.capitalize()} scale", "float",
                minimum=0.0, maximum=1_000_000, tab="Metadata",
                group="Physical Scale")
      for ax in ("time", "z", "y", "x")),
    *(ParamSpec(f"{ax}_unit", f"{ax.capitalize()} unit", "text",
                tab="Metadata", group="Physical Scale")
      for ax in ("time", "z", "y", "x")),
)

# Declaration order is the canonical presentation order. It mirrors the
# conversion form's tabs (Reader, Conversion, Downscaling, Metadata) and the
# group boxes within them.
_PARAM_ORDER: dict[str, int] = {
    spec.key: i for i, spec in enumerate(_PARAM_SPECS)}

_SPEC_BY_KEY: dict[str, ParamSpec] = {spec.key: spec for spec in _PARAM_SPECS}


# Placeholder column inserted between two categories.  A narrow blank gutter
# reads as a boundary far more clearly than a change of header text alone, which
# matters once the table is dozens of columns wide.
# Not a valid parameter name, so it can never collide with a real column.
SEPARATOR = "__separator__"


def with_separators(columns: list[str]) -> list[str]:
    """Insert a :data:`SEPARATOR` wherever the category changes.

    Never leading or trailing, and never doubled, so the table gains one thin
    gutter per boundary and nothing else.
    """
    out: list[str] = []
    previous = None
    for key in columns:
        tab = column_header(key)[0]
        if previous is not None and tab != previous:
            out.append(SEPARATOR)
        out.append(key)
        previous = tab
    return out


def parameter_tabs() -> list[str]:
    """The parameter categories, in the order the conversion form presents them.

    'Paths' is excluded: those columns are always shown and are not a category
    the user can toggle away.
    """
    tabs: list[str] = []
    for spec in _PARAM_SPECS:
        if spec.tab and spec.tab != "Paths" and spec.tab not in tabs:
            tabs.append(spec.tab)
    return tabs


def spec_for(key: str) -> ParamSpec | None:
    """The editor description for *key*, or None when it has no cell editor."""
    return _SPEC_BY_KEY.get(key)


def uneditable_reason(key: str) -> str | None:
    """Why *key* cannot be edited per row, or None when it can be."""
    if key in _PATH_COLUMNS:
        return None
    if key in _CLUSTER_KEYS:
        return "a cluster setting: one batch runs as a single job"
    if key == "compressor_params":
        return "edited together with 'compressor'"
    if key == "zarr_format":
        return "derived from 'OME-Zarr version': set that instead"
    if not _BIOFORMATS and key in _FULL_ONLY_KEYS:
        return "eubi-bridge-lite reads with micro-reader only: nothing to choose"
    if key not in _SPEC_BY_KEY:
        return "not editable per row"
    return None


def sort_keys(keys: Iterable[str]) -> list[str]:
    """Order *keys* as the conversion form presents them.

    Path columns lead, then parameters in :data:`_PARAM_SPECS` order.  Anything
    with no spec keeps a stable alphabetical position at the end, so an unknown
    column is still rendered rather than dropped.
    """
    def rank(key: str) -> tuple[int, float, str]:
        if key in _PATH_COLUMNS:
            return (0, _PATH_COLUMNS.index(key), "")
        if key in _PARAM_ORDER:
            return (1, _PARAM_ORDER[key], "")
        return (2, 0, key)

    return sorted(keys, key=rank)


def grouped_specs(keys: Iterable[str]) -> list[tuple[str, list[tuple[str, list[ParamSpec]]]]]:
    """*keys* nested as ``[(tab, [(group, [spec, ...]), ...]), ...]``.

    Mirrors the conversion form's own hierarchy: a tab holds group boxes, and a
    parameter that sits loose on a tab (no group box on the form) comes back
    under the empty group ``""`` so the caller can place it directly on the tab.

    Only the tabs and groups the selection actually touches are returned, but
    each keeps its position from :data:`_PARAM_SPECS`, so selecting x/y chunks
    and a downscaling flag yields Conversion(Chunking(...)) then Downscaling(...),
    never an alphabetical flattening.
    """
    tabs: dict[str, dict[str, list[ParamSpec]]] = {}
    for key in sort_keys(keys):
        spec = _SPEC_BY_KEY.get(key)
        if spec is None:
            continue
        groups = tabs.setdefault(spec.tab or "Other", {})
        groups.setdefault(spec.group, []).append(spec)
    return [(tab, list(groups.items())) for tab, groups in tabs.items()]


def column_header(key: str) -> tuple[str, str, str]:
    """Header text for column *key* as ``(tab, group, label)``.

    A flat table header cannot span columns, so the queue puts the group on its
    own line above the parameter label and leaves the tab to be conveyed by the
    header tint.  Path columns carry no hierarchy and return empty strings.
    """
    spec = _SPEC_BY_KEY.get(key)
    if spec is None:
        return "", "", key
    return spec.tab, spec.group, spec.label


def make_baseline(persisted: dict, ui_config: dict) -> dict:
    """Build the batch baseline: the saved config.

    Using the saved config as the anchor keeps the first row's deliberate
    changes visible as overrides.  Every setting a row needs can vary per row
    now (the crop ranges since decision E-10), so nothing is pinned from the
    live UI (*ui_config*, kept for the callers).
    """
    return deepcopy(persisted)

DEFAULT_BATCH_NAME = "batch.csv"
#: the config snapshot every batch of a folder shared until eubi-bridge 0.3.2: the last
#: save in the folder wrote it, whichever batch saved (decision E-4)
CONFIG_SNAPSHOT_NAME = "batch_config.json"
#: a shared snapshot written this close to a batch's CSV was saved with it (save writes
#: the CSV, then the snapshot)
SAVED_TOGETHER_S = 120


def config_snapshot_path(csv_path: str) -> str:
    """The batch's own config snapshot: ``<csv name>.config.json`` beside the CSV
    (eubi-bridge 0.3.3; batch.csv -> batch.config.json)."""
    root, _ = os.path.splitext(os.path.abspath(csv_path))
    return root + ".config.json"

#: Cluster settings renamed in 2026-10 (config_models.RENAMED_SETTINGS), as the
#: GUI's config snapshot spells them: a batch saved before keeps its values.
_RENAMED_UI_KEYS = {"maxWorkers": "maxProcesses", "maxConcurrency": "maxThreads",
                    "microReadConcurrency": "decodeThreads",
                    "bfReadConcurrency": "bioformatsThreads",
                    "memoryPerWorker": "slurmWorkerMemory"}


def _renamed_snapshot(config: Any) -> Any:
    """A saved batch's config snapshot with renamed cluster keys under their new
    names (the value kept), and the series keys beside a 0.2.x snapshot's scene keys
    (``series_ui``: a FutureWarning; both pairs are written back, as they are: pairs
    that differ stay so, and their warning says it)."""
    cluster = config.get("cluster") if isinstance(config, dict) else None
    if isinstance(cluster, dict):
        for old, new in _RENAMED_UI_KEYS.items():
            if old in cluster:
                cluster.setdefault(new, cluster.pop(old))
    reader = config.get("reader") if isinstance(config, dict) else None
    if isinstance(reader, dict):
        config["reader"] = series_ui(reader, on_save=INDEX_SAVE_KEEPS)
    return config


def _renamed_columns(columns) -> dict:
    """{column: the setting it holds} for a batch.csv header: the old names of renamed
    settings (a 0.2.x ``scene_index`` column) under their new names, warned about once
    per table (``rename_settings``). An old index column beside its new one (a batch
    eubi-bridge 0.3.0 saved: both, plan 8.32) is left out here and merged per row
    (``_merge_index_columns``)."""
    columns = [c for c in columns if c]
    columns = [c for c in columns if not (c in RENAMED_INDEX_SETTINGS
                                          and RENAMED_INDEX_SETTINGS[c] in columns)]
    kept = rename_settings({c: c for c in columns})
    return {column: name for name, column in kept.items()}


def _merge_index_columns(row: dict, raw: dict, where: str) -> None:
    """Into *row*, the old index column's cell of *raw* (a batch.csv holding both
    names): taken when the row's new cell is blank, else checked against it
    (``resolve_index_pair``: silent when equal, a SeriesIndexConflictWarning naming
    both when not; the new one is kept, and saving the batch writes it under both
    names, which the warning says)."""
    for old, new in RENAMED_INDEX_SETTINGS.items():
        if new not in raw or raw.get(old) in (None, ""):
            continue
        if new in row:
            resolve_index_pair(raw[old], row[new], where=where,
                               on_save=INDEX_SAVE_REPLACES)
        else:
            row[new] = raw[old]


def _with_old_index_columns(columns: list) -> list:
    """*columns* with each renamed index setting's old name right after the new one:
    a saved batch.csv carries both, equal, for several releases (plan 8.32), so an
    eubi-bridge 0.2.x opening it reads the same series."""
    old_of = {new: old for old, new in RENAMED_INDEX_SETTINGS.items()}
    out = []
    for column in columns:
        out.append(column)
        if column in old_of:
            out.append(old_of[column])
    return out


# ── value serialisation ───────────────────────────────────────────────────────

def _is_csv_scalar(value: Any) -> bool:
    """True when *value* survives a write/read round-trip through a CSV cell."""
    return value is None or isinstance(value, (str, int, float, bool))


def to_cell(value: Any) -> str:
    """Render *value* into a CSV cell.

    Also used by the GUI table so the queue displays exactly what will be
    written to disk.

    Integer sequences become comma-joined strings (``[1, 2]`` -> ``"1,2"``),
    which the index validators in ``config_models`` accept directly.  ``None``
    becomes an empty cell, which ``ebridge.to_zarr`` skips so the global value
    applies.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, dict):
        # JSON, so ConversionConfig can parse it back out of the cell.
        # sort_keys keeps the rendering stable, so two equal dicts always
        # compare equal regardless of insertion order.
        return json.dumps(value, sort_keys=True)
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value)
    return str(value)


def _canonical(value: Any) -> Any:
    """Normalise a value so equal settings compare equal across representations.

    The same setting can reach us as a typed Python value (straight from the UI)
    or as text/float parsed back out of a CSV: ``128`` vs ``128.0`` vs
    ``"128"``, or ``[1, 2]`` vs ``"1,2"``.  Comparing raw values would mark
    unchanged cells as modified after a batch is reloaded.
    """
    if value is None or value == "":
        return ""
    if isinstance(value, bool):          # before int: bool is an int subclass
        return "True" if value else "False"
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.capitalize()
    try:
        return float(value)              # 128, 128.0 and "128" all collapse here
    except (TypeError, ValueError):
        pass
    return to_cell(value)                # dicts/sequences via their CSV form


def values_equal(a: Any, b: Any) -> bool:
    """True when two values mean the same setting."""
    return _canonical(a) == _canonical(b)


# Parameters whose ``None`` means "compute it automatically" rather than "unset".
# A CSV cannot write None (blank already means "use the config"), so these carry
# the literal string 'auto', exactly as ``dtype`` already does.
_AUTO_SENTINEL_KEYS = frozenset({"n_layers"})


#: tri-state settings a cell spells as words: None / True / False
_TRISTATE = {"export_acquisition_metadata": {None: "auto", True: "on", False: "off"},
             "as_plate": {None: "auto", True: "on", False: "off"}}


def _to_sentinel(key: str, value: Any) -> Any:
    """Render *value* for a cell, turning an auto-meaning None into 'auto'."""
    if key in _AUTO_SENTINEL_KEYS and value is None:
        return "auto"
    if key in _TRISTATE and (value is None or isinstance(value, bool)):
        return _TRISTATE[key][value]
    return value


def from_sentinel(key: str, value: Any) -> Any:
    """Invert :func:`_to_sentinel`, so 'auto' becomes None for the CLI."""
    if key in _AUTO_SENTINEL_KEYS and isinstance(value, str)             and value.strip().lower() == "auto":
        return None
    if key in _TRISTATE and isinstance(value, str):
        words = {word: state for state, word in _TRISTATE[key].items()}
        return words.get(value.strip().lower(), value)
    return value


def default_compressor_params(compressor: Any) -> dict:
    """Parameters a freshly chosen *compressor* should start from.

    Codec parameters are not interchangeable: handing blosc's ``cname`` to
    ``GZip`` raises TypeError at write time.  Switching codec therefore has to
    replace the parameter dict, not inherit the previous codec's.
    """
    name = str(compressor or "").strip().lower()
    if name == "blosc":
        return {"cname": "lz4", "clevel": 5, "shuffle": 1}
    if name in ("gzip", "zstd", "bz2"):
        return {"level": 5}
    return {}


def _overridable(value: Any) -> bool:
    """True when *value* can be carried as a per-row override."""
    if _is_csv_scalar(value):
        return True
    # Dicts travel as JSON; ConversionConfig parses compressor_params back.
    if isinstance(value, dict):
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            return False
        return True
    # Sequences of ints round-trip as "1,2" and are understood by the
    # series/view/illumination/tile index validators.
    return (isinstance(value, (list, tuple))
            and all(isinstance(v, int) for v in value))


# ── batch model ───────────────────────────────────────────────────────────────

#: in a row: the parameters the user set (Edit Cells, a loaded CSV) -- shown
#: and written even when equal to the config, so a value someone chose is never
#: displayed as a blank "inherit" cell.  Not a parameter itself.
_EXPLICIT = "_explicit"


def _explicit(row: dict[str, Any]) -> set:
    return row.get(_EXPLICIT) or set()


class BatchModel:
    """An ordered queue of conversion rows plus the config they diff against.

    The first :meth:`add` captures the active GUI config as the batch baseline.
    Every later row stores only the parameters that differ from that baseline,
    so the CSV stays narrow and readable and rows inherit the rest at run time.
    """

    def __init__(self, full: bool = False) -> None:
        # Categories the user asked to see in full, over and above the columns
        # that appear because a row deviates from the config.
        self.shown_tabs: set[str] = set()
        self._rows: list[dict[str, Any]] = []
        self._base_config: dict | None = None
        # load(): the config snapshot file applied, or why none was (decision E-4)
        self.snapshot_path: str | None = None
        self.snapshot_note: str | None = None
        # Config that highlighting compares against, and its cached flat form.
        self._compare_config: dict | None = None
        self._compare_kwargs: dict[str, Any] | None = None
        # Full table: write every parameter on every row instead of only the
        # deviations.  Rows become self-describing at the cost of width.
        self.full = full

    # -- state -----------------------------------------------------------

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def rows(self) -> list[dict[str, Any]]:
        return self._rows

    @property
    def base_config(self) -> dict | None:
        return self._base_config

    def set_baseline(self, config: dict) -> None:
        """Fix the config that rows are diffed against.

        Must be set before the first :meth:`add`, otherwise that row is compared
        against itself and records no overrides at all.
        """
        self._base_config = deepcopy(config)
        self._compare_kwargs = None          # baseline may now be the comparison

    def set_cluster(self, cluster: dict) -> None:
        """Replace the baseline's cluster section (camelCase, as the UI builds it).

        Cluster settings describe the machine a batch runs on, not the batch, so
        the page keeps them in step with its Cluster tab instead of leaving them
        frozen at whatever the config file held when the first row was added.
        No row can override them, so no row's recorded differences change.
        """
        if self._base_config is None:
            return
        self._base_config["cluster"] = deepcopy(cluster)
        self._compare_kwargs = None

    def clear(self) -> None:
        self._rows.clear()
        self._base_config = None

    def remove(self, index: int) -> None:
        del self._rows[index]
        if not self._rows:
            self._base_config = None

    def remove_many(self, indices: Iterable[int]) -> int:
        """Drop every row in *indices*; returns how many went.

        Deleting in descending order so that each removal cannot shift the
        positions of the ones still to come -- the reason this belongs here
        rather than in a caller's loop.  Indices need not be contiguous or
        sorted, and unknown ones are ignored so a stale selection cannot raise.
        """
        wanted = sorted({i for i in indices if 0 <= i < len(self._rows)},
                        reverse=True)
        for index in wanted:
            del self._rows[index]
        if not self._rows:
            self._base_config = None
        return len(wanted)

    def duplicate(self, index: int) -> None:
        self._rows.insert(index + 1, deepcopy(self._rows[index]))

    def duplicate_many(self, indices: Iterable[int]) -> list[int]:
        """Copy every row in *indices*; returns where the copies landed.

        Each copy goes directly after its own original rather than in a block
        at the end, so it stays next to what it was copied from -- which is
        what makes the usual next step, editing one field on the copy, readable.

        Inserting in descending order keeps the not-yet-copied indices valid,
        the same reason :meth:`remove_many` deletes that way.
        """
        wanted = sorted({i for i in indices if 0 <= i < len(self._rows)},
                        reverse=True)
        for index in wanted:
            self._rows.insert(index + 1, deepcopy(self._rows[index]))
        # Each copy sits one past its original, shifted by the copies made
        # before it in the final list.
        ascending = sorted(wanted)
        return [index + offset + 1
                for offset, index in enumerate(ascending)]

    def move(self, index: int, delta: int) -> int:
        """Move a row by *delta* positions; returns its new index."""
        new_index = max(0, min(len(self._rows) - 1, index + delta))
        if new_index != index:
            self._rows.insert(new_index, self._rows.pop(index))
        return new_index

    # -- building --------------------------------------------------------

    def add(
        self,
        ui_config: dict,
        input_paths: Iterable[str],
        output_path: str,
    ) -> list[str]:
        """Append one row per input path.

        Returns a list of human-readable warnings, currently the parameters
        that differ from the baseline but cannot be stored per row.  Those keep
        the baseline value, so the caller should surface the warning rather than
        silently produce a batch that behaves unexpectedly.

        If no baseline was set, *ui_config* becomes it, which means this first
        row is diffed against itself and records nothing.  Callers should call
        :meth:`set_baseline` with the persisted config first so that settings
        the user changed before the first add are still visible as overrides.
        """
        if self._base_config is None:
            self._base_config = deepcopy(ui_config)

        base_kwargs = _build_kwargs(self._base_config)
        row_kwargs = _build_kwargs(ui_config)

        overrides: dict[str, Any] = {}
        blocked: list[str] = []

        # Walk the union of both key sets.  _build_kwargs() emits some keys only
        # conditionally (target_chunk_mb, the physical-scale overrides), so a key
        # the baseline has and this row drops is a real difference too, and one
        # a CSV cannot express, since a blank cell means "inherit", not "unset".
        for key in set(row_kwargs) | set(base_kwargs):
            if key not in row_kwargs:
                if key not in _HARMLESS_WHEN_ABSENT:
                    blocked.append(key)
                continue
            value = _to_sentinel(key, row_kwargs[key])
            if _to_sentinel(key, base_kwargs.get(key)) == value:
                continue
            # Anything without a per-row editor keeps the baseline value, so the
            # user must be told rather than have their change silently dropped.
            # Coupled riders are exempt: they travel with the key that owns them.
            if key in _DERIVED:
                continue                     # follows its source key, stored per row
            if (not _overridable(value)
                    or (key not in _COUPLED_RIDERS
                        and uneditable_reason(key) is not None)):
                blocked.append(key)
                continue
            overrides[key] = value

        # Emit coupled keys as a unit: a row that changed the codec but inherited
        # the previous codec's parameters would raise TypeError at write time.
        for group in _COUPLED_KEYS:
            if group & set(overrides):
                for key in group:
                    if key not in overrides and key in row_kwargs:
                        overrides[key] = row_kwargs[key]

        # Rows keep every writable parameter, not just the deviations.  Sparse
        # vs full is then purely a rendering choice (see :meth:`columns` and
        # :meth:`cell`), so the view can be switched after rows were added.
        # Only keys a row can actually override are stored.  Cluster settings and
        # derived values would otherwise surface as full-table columns that
        # reject every edit: visible, unexplained, and unusable.
        storable = {k: _to_sentinel(k, v) for k, v in row_kwargs.items()
                    if _overridable(v)
                    and (k in _COUPLED_ALL or uneditable_reason(k) is None)}

        # Anything with an editor but no value in row_kwargs starts blank.
        # _build_kwargs describes a conversion call rather than a row, so it
        # leaves out settings that travel separately (concatenation) and ones
        # emitted only when a form toggle is on (the physical scales).  Without
        # this the parameter has an editor the queue can never show, because a
        # column exists only where some row carries the key.  None is exactly
        # what a blank cell means: inherit.
        for spec in _PARAM_SPECS:
            if (spec.key not in storable and spec.key not in _PATH_COLUMNS
                    and uneditable_reason(spec.key) is None):
                storable.setdefault(spec.key, None)

        for path in input_paths:
            self._rows.append({
                "input_path": path,
                "output_path": output_path,
                **storable,
            })

        return blocked

    def common_value(self, row_indices: Iterable[int], key: str) -> tuple[Any, bool]:
        """The value *key* holds across *row_indices*.

        Returns ``(value, agreed)``.  When the selected rows disagree, *agreed*
        is False and the caller should show an empty editor so that leaving it
        alone does not flatten the differences.
        """
        values = [self._rows[i].get(key) for i in row_indices]
        if not values:
            return None, False
        first = values[0]
        if all(values_equal(first, v) for v in values[1:]):
            return first, True
        return None, False

    def update_cells(self, row_indices: Iterable[int], key: str, value: Any) -> None:
        """Set *key* to *value* on every row in *row_indices*.

        Coupled keys are written as a set so a row can never carry a codec
        without its matching parameters (see :data:`_COUPLED_KEYS`).  The value
        is stored even when it equals the baseline: rows hold every writable
        parameter and it is :meth:`cell` that decides what a sparse view emits,
        so storing the baseline value here is exactly how an override is undone.
        """
        if key not in _PATH_COLUMNS and uneditable_reason(key) is not None:
            raise KeyError(f"{key!r} cannot be overridden per row")
        if not _overridable(value):
            raise ValueError(f"{value!r} cannot be stored in a CSV cell")
        if key in _PATH_COLUMNS and not str(value).strip():
            raise ValueError(f"{key!r} cannot be blank")
        if key in RANGE_KEYS:
            if is_blank_cell(value):
                # a blank range is the config's (a cell cannot say "uncropped"
                # under a config that crops)
                self.reset_cells(row_indices, key)
                return
            start, stop = range_value(value, _SPEC_BY_KEY[key].label)
            value = f"{start},{stop}"

        base = self._effective_kwargs()
        for index in row_indices:
            row = self._rows[index]
            row[key] = value
            row.setdefault(_EXPLICIT, set()).add(key)
            if key == "compressor":
                # The previous codec's parameters are meaningless for the new
                # one: blosc's cname/shuffle passed to GZip raise TypeError.
                # Keep them only while the codec is unchanged.
                row["compressor_params"] = (
                    dict(base.get("compressor_params") or {})
                    if values_equal(base.get("compressor"), value)
                    else default_compressor_params(value))

    def reset_cells(self, row_indices: Iterable[int], key: str) -> None:
        """Drop *key*'s override on every row in *row_indices*.

        The row goes back to the baseline value, which is what a blank cell
        means when ``ebridge.to_zarr`` merges the table.
        """
        if key in _PATH_COLUMNS:
            # A path is the row's identity, not an override: there is no
            # baseline to fall back to, and a blank cell would be unrunnable.
            raise KeyError(f"{key!r} has no baseline to fall back to")
        if uneditable_reason(key) is not None:
            raise KeyError(f"{key!r} cannot be overridden per row")
        base = self._effective_kwargs()
        for index in row_indices:
            _explicit(self._rows[index]).discard(key)
        if key not in base:
            for index in row_indices:
                self._rows[index].pop(key, None)
            return
        for index in row_indices:
            self._rows[index][key] = base[key]

    # -- expanding (decision E-11) --------------------------------------

    @staticmethod
    def _row_values(row: dict[str, Any]) -> dict[str, Any]:
        """The parameters *row* states (no paths, no blanks)."""
        return {k: v for k, v in row.items()
                if k not in _PATH_COLUMNS and k != _EXPLICIT
                and v is not None and v == v}

    def row_job(self, row: dict[str, Any]):
        """The ConversionJob *row* runs as: the baseline, then the row's own values
        (raises what the job model raises for a setting it refuses)."""
        from eubi_bridge.core.config_models import ConversionJob
        merged = {**self._effective_kwargs(),
                  **{k: from_sentinel(k, v) for k, v in self._row_values(row).items()}}
        if merged.get("dtype") == "auto":
            merged["dtype"] = None
        return ConversionJob.from_kwargs(str(row.get("input_path") or ""),
                                         str(row.get("output_path") or ""), merged)

    def _effective(self, row: dict[str, Any], key: str) -> Any:
        return row[key] if key in row else self._effective_kwargs().get(key)

    def _in_group(self, row: dict[str, Any]) -> str:
        """The aggregative group *row* belongs to, or ''."""
        return sanitise_group_name(self._effective(row, AGGREGATIVE_GROUP_COLUMN) or "")

    def _folder_files(self, row: dict[str, Any]) -> list[tuple[str, str]]:
        """``[(file, output folder)]`` for a folder row: the files below it (the
        batch's include / exclude patterns; a plate's or set's files as its main
        file, once), each with the folder its output goes to (mirrored below the
        row's output folder, as a run mirrors a ticked folder, Workplan E28)."""
        from eubi_bridge.qt_gui.workers.conversion_worker import _split_patterns
        from eubi_bridge.utils.path_utils import (input_mains, mirrored_output,
                                                  take_filepaths_from_path)
        folder = os.path.abspath(str(row["input_path"]))
        output = str(row.get("output_path") or "")
        base = self._base_config or {}
        paths = take_filepaths_from_path(
            folder, includes=_split_patterns(base.get("includePattern", "")),
            excludes=_split_patterns(base.get("excludePattern", "")), output_path=output)
        mains = list(dict.fromkeys(m for m in input_mains([str(p) for p in paths])
                                   if m is not None))
        return [(m, mirrored_output(m, [folder], output) or output) for m in mains]

    def expand(self, index: int, lister=None) -> tuple[list[int], list[str]]:
        """Replace row *index* by one row per image it writes; returns the rows that
        now stand in its place and notes for the user.

        A file row gets one row per image (``series_index``, and the view or
        illumination index when those are written one by one): the image's
        selectors are written on its row, and the rest of the row is copied.
        A folder row becomes one row per file first (each mirrored as a run
        mirrors a ticked folder), and each file row is expanded in turn.  Tiles
        are never split (they follow the mosaic setting), and a file of one
        image keeps its row.

        Refused (ValueError, the row unchanged): a row of an aggregative group,
        whose rows build one joined image, and a plate, which is written whole.
        *lister* (``job -> [selection] | None``) lists a row's images; by default
        ``pyramid_path.list_images``, which opens the file and reads no pixels.
        """
        group = self._in_group(self._rows[index])
        if group:
            raise ValueError(
                f"its rows build one joined image (aggregative group {group!r}): a "
                f"group is not expanded; give its rows the same region instead")
        rows, notes, plates = self._expand(index, lister)
        if plates == [index] and rows == [index]:
            raise ValueError(_PLATE_WHOLE)
        return rows, notes

    def _expand(self, index: int, lister=None) -> tuple[list[int], list[str], list[int]]:
        """:meth:`expand`, also returning the plate rows among the result."""
        from eubi_bridge.utils.path_utils import _is_input_folder
        if lister is None:
            from eubi_bridge.conversion.pyramid_path import list_images as lister
        row = self._rows[index]
        if _is_input_folder(row.get("input_path")):
            files = self._folder_files(row)
            if not files:
                raise ValueError(f"no input files below {row['input_path']}")
            file_rows = []
            for path, output in files:
                copy = deepcopy(row)
                copy["input_path"], copy["output_path"] = path, output
                file_rows.append(copy)
            self._rows[index:index + 1] = file_rows
            count, notes, plates = 0, [], []
            # each file row in turn, from the last, so the earlier indices hold
            for offset in reversed(range(len(file_rows))):
                name = os.path.basename(file_rows[offset]["input_path"])
                try:
                    taken, more, found = self._expand(index + offset, lister)
                except Exception as exc:              # noqa: BLE001 - reported
                    taken, more, found = [index + offset], [
                        f"{name}: {str(exc).splitlines()[0]}"], []
                if found:
                    more = [f"{name}: {_PLATE_WHOLE}"] + more
                added = len(taken) - 1
                plates = found + [p + added for p in plates]
                count += len(taken)
                notes = more + notes
            return list(range(index, index + count)), notes, plates
        images = lister(self.row_job(row))
        if images is None:
            return [index], [], [index]
        if len(images) <= 1:
            return [index], [], []
        new_rows = []
        for picks in images:
            copy = deepcopy(row)
            copy.update(picks)
            copy[_EXPLICIT] = set(_explicit(row)) | set(picks)
            new_rows.append(copy)
        self._rows[index:index + 1] = new_rows
        return list(range(index, index + len(new_rows))), [], []

    def prepare_region(self, row_indices: Iterable[int],
                       lister=None) -> tuple[list[int], list[str], list[int]]:
        """Get *row_indices* ready to carry a region (decision E-11): a row that
        writes several images is expanded first, so the region is set on each image
        row.  Returns ``(rows, notes, refused)``: the rows to set it on (indices
        after expanding), what happened, and the rows refused (plates, which are
        written whole).  Rows of an aggregative group keep their row: the region
        is cut from the joined image, and the group's rows must agree (checked by
        :meth:`validate`).  A row whose images cannot be listed keeps its row too,
        with a note."""
        from eubi_bridge.utils.path_utils import _is_input_folder
        if lister is None:
            from eubi_bridge.conversion.pyramid_path import list_images as lister
        wanted = sorted({i for i in row_indices if 0 <= i < len(self._rows)})
        targets: list[int] = []
        refused: list[int] = []
        notes: list[str] = []
        # from the last, so expanding a row leaves the earlier indices valid; the
        # rows found so far shift by what each expansion added
        for index in reversed(wanted):
            row = self._rows[index]
            name = os.path.basename(str(row.get("input_path", "")))
            plates, more = [], []
            if self._in_group(row):
                taken = [index]
            else:
                try:
                    folder = _is_input_folder(row.get("input_path"))
                    taken, more, plates = self._expand(index, lister)
                    if plates == [index] and taken == [index]:
                        more = [f"{name}: {_REGION_ON_PLATE}"]
                    elif folder:
                        more.insert(0, f"{name}: a folder, expanded into {len(taken)} "
                                       f"rows")
                    elif len(taken) > 1:
                        more.insert(0, f"{name}: {len(taken)} images, expanded into "
                                       f"{len(taken)} rows")
                except Exception as exc:             # noqa: BLE001 - reported
                    taken = [index]
                    more = [f"{name}: its images could not be listed "
                            f"({str(exc).splitlines()[0]}); the region applies to "
                            f"every image the row writes"]
            notes = more + notes
            added = len(taken) - 1
            targets = [t + added for t in targets]
            refused = [r + added for r in refused]
            targets[:0] = [t for t in taken if t not in plates]
            refused[:0] = plates
        return targets, notes, refused

    # -- views -----------------------------------------------------------

    def set_compare_config(self, config: dict | None) -> None:
        """Set the global config that highlighting compares rows against.

        Kept separate from the baseline: the baseline is frozen when the batch
        starts and defines run-time inheritance, whereas this tracks whichever
        config file is currently selected, so highlighting stays meaningful if
        the user loads a different one.
        """
        self._compare_config = deepcopy(config) if config else None
        self._compare_kwargs = None          # invalidate cache

    def _comparison_kwargs(self) -> dict[str, Any]:
        """Flat kwargs of the config rows are highlighted against (cached)."""
        if self._compare_kwargs is None:
            source = self._compare_config or self._base_config
            self._compare_kwargs = _build_kwargs(source) if source else {}
        return self._compare_kwargs

    def differs(self, row: dict[str, Any], key: str) -> bool:
        """True when *row* sets *key* to something other than the global config."""
        if key in _PATH_COLUMNS or key not in row:
            return False
        return not values_equal(
            _to_sentinel(key, self._comparison_kwargs().get(key)), row[key])

    def _effective_kwargs(self) -> dict[str, Any]:
        """Flat kwargs a row inherits when it does not state a value itself."""
        if self._base_config is None:
            return {}
        return _build_kwargs(self._base_config)

    def cell(self, row: dict[str, Any], key: str) -> Any:
        """Value to render/write for *key*.

        In sparse mode only deviations are emitted. A blank cell means "inherit
        the baseline", which is exactly how ``ebridge.to_zarr`` reads it.  In full
        mode every row states its effective value, including for keys the row
        never captured: ``_build_kwargs`` emits some conditionally (e.g.
        ``target_chunk_mb`` only when auto-chunking is on), so those are filled
        from the baseline the row would otherwise have inherited.
        """
        if key in _PATH_COLUMNS:
            return row.get(key)
        if self.full:
            return (row[key] if key in row
                    else _to_sentinel(key, self._effective_kwargs().get(key)))
        if key not in row:
            return None
        if self.differs(row, key) or key in _explicit(row) or any(
                key in group and _explicit(row) & group for group in _COUPLED_KEYS):
            return row[key]
        return None

    def is_inert(self, row: dict[str, Any], key: str,
                 _seen: frozenset[str] = frozenset()) -> bool:
        """True when *key*'s parent switch makes it have no effect for *row*.

        Manual chunk sizes do nothing while ``auto_chunk`` is on, so showing them
        as ordinary values invites the reading that a manual edit will override
        the automatic choice.  The parent's effective value is what the row will
        actually run with: its own override when it has one, else the baseline's.
        """
        spec = _SPEC_BY_KEY.get(key)
        if spec is None or not spec.depends_on or key in _seen:
            return False
        parent = row.get(spec.depends_on)
        if parent is None:
            parent = self._effective_kwargs().get(spec.depends_on)
        if parent is None:
            return False
        # A parent that is itself inert cannot make anything live: with
        # keep_existing_resolutions on, n_layers is ignored, so min_dimension_size
        # (which depends on n_layers) is ignored too.
        if self.is_inert(row, spec.depends_on, _seen | {key}):
            return True
        if spec.active_when == NON_BLANK:
            return str(parent).strip() == "" or parent != parent
        if isinstance(spec.active_when, bool):
            return bool(parent) != spec.active_when
        if isinstance(spec.active_when, tuple):
            return not any(values_equal(parent, v) for v in spec.active_when)
        return not values_equal(parent, spec.active_when)

    def config_value(self, key: str) -> Any:
        """What *key* falls back to when a row states nothing, or None.

        This is the value a blank cell resolves to at run time, so it is what
        the editor's reset button puts back.  Paths have no such fallback.
        """
        if key in _PATH_COLUMNS:
            return None
        return _to_sentinel(key, self._effective_kwargs().get(key))

    def parent_switch(self, key: str) -> str:
        """The parameter *key* is subordinate to, or '' when it stands alone."""
        spec = _SPEC_BY_KEY.get(key)
        return spec.depends_on if spec else ""

    def inert_reason(self, row: dict[str, Any], key: str) -> str:
        """Why *key* does nothing for *row*, or '' when it is live.

        States the parent's actual disabling value rather than naming the
        parent alone: "apply_smart_downscaling" by itself reads as though
        enabling it is what disables the dependant, which is the opposite of
        what it does.
        """
        if not self.is_inert(row, key):
            return ""
        spec = _SPEC_BY_KEY.get(key)
        if spec is None or not spec.depends_on:
            return ""
        parent = spec.depends_on
        # Report the parent's own condition when the chain is what disables
        # this one, so the message names the setting the user has to change.
        if self.is_inert(row, parent):
            return self.inert_reason(row, parent)
        if spec.active_when == NON_BLANK:
            return f"{parent} is empty"
        if isinstance(spec.active_when, bool):
            return f"{parent}={not spec.active_when}"
        if isinstance(spec.active_when, tuple):
            return f"{parent} is not one of {', '.join(map(str, spec.active_when))}"
        return f"{parent}!={spec.active_when}"

    def columns(self, for_csv: bool = False) -> list[str]:
        """Path columns first, then the parameter columns this view needs.

        Ordered the way the conversion form presents its parameters rather than
        alphabetically, so a wide table stays scannable: related settings
        (chunking, downscaling) sit together instead of being scattered by name.

        *for_csv* keeps columns that must reach the file but have no editor of
        their own. ``compressor_params`` rides along with ``compressor`` and
        would break the written batch if it were dropped.
        """
        # Every row carries the same keys, so each column is one question --
        # "is this shown?" -- not one question per row.  Asking it per row made
        # this rows x keys deviation checks (1.3M for 20k rows) to produce ~65
        # answers, seconds of stall on every queue edit.  Keys are collected
        # once, then each is decided with a scan that stops at the first
        # deviating row.
        candidates: dict[str, None] = {}          # insertion-ordered set
        for row in self._rows:
            for key in row:
                if key in _PATH_COLUMNS or key == _EXPLICIT:
                    continue
                if not for_csv and key in _COUPLED_RIDERS:
                    continue
                candidates.setdefault(key)

        baseline = self._comparison_kwargs()
        extra: set[str] = set()
        for key in candidates:
            # A column always appears once some row deviates from the config:
            # shown_tabs only *adds* categories, it never hides a deviation the
            # user needs to see.  The cheap, row-independent tests come first so
            # a shown category skips the row scan entirely.
            if self.full or column_header(key)[0] in self.shown_tabs:
                extra.add(key)
                continue
            # Hoisted out of the loop: ``differs`` would otherwise rebuild this
            # comparison value for every row.
            want = _to_sentinel(key, baseline.get(key))
            if any(key in row and (key in _explicit(row)
                                   or not values_equal(want, row[key]))
                   for row in self._rows):
                extra.add(key)
        return [*_PATH_COLUMNS, *sort_keys(extra)]

    # -- validation ------------------------------------------------------

    def _setting_problems(self) -> list[str]:
        """Rows whose settings a conversion would refuse, found before anything runs:
        a choice the editor does not offer (an older CSV), or a combination the
        conversion's own rules reject (a codec the OME-Zarr version does not take).
        Each distinct combination of settings is checked once. In eubi-bridge-lite, a
        row that needs the full one (a Bio-Formats reader from an older CSV) is reported
        as the conversion would refuse it."""
        from eubi_bridge.utils.capabilities import NeedsFullEubiBridge, check_run
        found: list[str] = []
        verdicts: dict[str, str] = {}
        for i, row in enumerate(self._rows, 1):
            values = self._row_values(row)
            for key, value in values.items():
                spec = _SPEC_BY_KEY.get(key)
                if spec is not None and spec.kind == "choice" and str(value) not in spec.choices:
                    found.append(f"Row {i}: {spec.label} '{value}' is not one of "
                                 f"{', '.join(spec.choices)}.")
            signature = repr(sorted(((k, str(v)) for k, v in values.items())))
            if signature not in verdicts:
                try:
                    job = self.row_job(row)
                    check_run(job.metadata.metadata_reader, job.readers.pixel_reader,
                              job.cluster.on_slurm, job.readers.force_bioformats)
                    verdicts[signature] = ""
                except NeedsFullEubiBridge as exc:
                    needs = [line.strip(" -") for line in str(exc).splitlines()
                             if line.startswith("  - ")]
                    verdicts[signature] = ("needs the full eubi-bridge: "
                                           + "; ".join(needs))
                except Exception as exc:                      # noqa: BLE001 - reported
                    errors = getattr(exc, "errors", None)
                    if callable(errors):
                        first = errors()[0]
                        message = str(first.get("msg", exc)).removeprefix("Value error, ")
                    else:
                        message = str(exc).splitlines()[0]
                    verdicts[signature] = message
            if verdicts[signature]:
                found.append(f"Row {i}: {verdicts[signature]}")
        return found

    def validate(self) -> list[str]:
        """Check the batch for problems that would only surface mid-run."""
        problems: list[str] = []

        if not self._rows:
            problems.append("Batch is empty.")
            return problems

        for i, row in enumerate(self._rows, 1):
            src = row.get("input_path", "")
            if not src:
                problems.append(f"Row {i}: no input path.")
            elif not os.path.exists(src):
                problems.append(f"Row {i}: input does not exist: {src}")
            if not row.get("output_path"):
                problems.append(f"Row {i}: no output path.")
            for ax in ("time", "z", "y", "x"):       # a CSV row may hold any text
                try:
                    parse_scale(row.get(f"{ax}_scale"), f"{ax.capitalize()} scale")
                except ValueError as exc:
                    problems.append(f"Row {i}: {exc}")
            for key in RANGE_KEYS:
                try:
                    range_value(row.get(key), _SPEC_BY_KEY[key].label)
                except ValueError as exc:
                    problems.append(f"Row {i}: {exc}")

        problems.extend(self._setting_problems())

        # Concatenation settings that will not take effect.  Checked here rather
        # than when a row is added because the queue can reach this state later
        # too -- clearing the group column in Edit Cells gets there just as
        # readily -- and validate() sees the rows as they finally are.
        from eubi_bridge.utils.table import Table
        frame = Table([
            {AGGREGATIVE_GROUP_COLUMN: row.get(AGGREGATIVE_GROUP_COLUMN),
             "concatenation_axes": row.get("concatenation_axes")}
            for row in self._rows
        ])
        problems.extend(concat_without_group_problems(
            frame, self._effective_kwargs()))

        # A group's rows build one joined image and its region is cut from it, so
        # the rows of a group must give the same ranges (decision E-11).
        base = self._effective_kwargs()
        groups: dict[str, list[int]] = {}
        for i, row in enumerate(self._rows):
            group = sanitise_group_name(row.get(AGGREGATIVE_GROUP_COLUMN, ""))
            if group:
                groups.setdefault(group, []).append(i)
        for group, members in groups.items():
            table = Table([{key: self._rows[i].get(key) for key in RANGE_KEYS}
                           for i in members], RANGE_KEYS)
            try:
                resolve_group_ranges(group, table, base)
            except ValueError as exc:
                rows = ", ".join(str(i + 1) for i in members)
                problems.append(f"Rows {rows}: {exc}")

        # A duplicated output path means one conversion silently overwrites
        # another; easy to create by adding the same file twice.  Rows in the
        # same aggregative group are exempt: they are meant to share an output,
        # and their group name prefixes it, so two groups holding a file of the
        # same name no longer collide.  Rows of one file that pick different
        # images (an expanded row each) write different outputs: they collide
        # only where their selections share an image.  Rows are the same file by
        # its whole path: files of one name in different folders (Viventis names
        # every position's companion ome-tiff.companion.ome) get outputs of their
        # own when the table runs (dataset_names / disambiguate_output_names in
        # ebridge._output_places), so they do not collide.
        seen: dict[tuple[str, str], list[int]] = {}
        for i, row in enumerate(self._rows, 1):
            if sanitise_group_name(row.get(AGGREGATIVE_GROUP_COLUMN, "")):
                continue
            src = str(row.get("input_path", ""))
            out = str(row.get("output_path", ""))
            key = (_same_place(out), _same_place(src))
            earlier = [j for j in seen.get(key, [])
                       if _selections_overlap(self._rows[j - 1], row, base)]
            if earlier:
                problems.append(
                    f"Row {i}: same output target as row {earlier[0]} "
                    f"({src} -> {out}) : one would overwrite the other."
                )
            seen.setdefault(key, []).append(i)

        return problems

    # -- persistence -----------------------------------------------------

    def to_table(self):
        """Return the queue as a table (``utils.table.Table``), the same rows
        :meth:`save` writes.

        ``ebridge.to_zarr`` accepts a table directly, so a batch can be run
        without writing a CSV first.  Saving stays a deliberate act ("keep this
        batch"), rather than a step every run has to perform.

        Absolute paths are kept: unlike the CSV, an in-memory table has no
        directory to be relative to.  Cells follow the current view mode, so a
        blank cell means "use the config snapshot", exactly as in the file.

        Sentinels such as ``n_layers='auto'`` are left as they are.  Converting
        them here would make "compute it automatically" indistinguishable from
        an empty cell, which means "use the config value"; ``to_zarr`` resolves
        them per row, the same way it does for a table read from disk.
        """
        from eubi_bridge.utils.table import Table

        columns = self.columns(for_csv=True)
        records = []
        for row in self._rows:
            records.append({
                column: (row.get(column) if column in _PATH_COLUMNS
                         else self.cell(row, column))
                for column in columns
            })
        return Table(records, columns)

    def save(self, csv_path: str) -> str:
        """Write ``batch.csv`` plus its config snapshot; returns the CSV path.

        Paths are written relative to the CSV's own directory whenever possible,
        matching how ``take_filepaths`` resolves them, so the folder stays
        portable across machines.
        """
        csv_path = os.path.abspath(csv_path)
        base_dir = os.path.dirname(csv_path)
        os.makedirs(base_dir, exist_ok=True)

        columns = self.columns(for_csv=True)
        # the series index under both names, equal (plan 8.32; RENAMED_INDEX_SETTINGS)
        header = _with_old_index_columns(columns)
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            for row in self._rows:
                cells = {col: to_cell(_relativise(row.get(col), base_dir)
                                      if col in _PATH_COLUMNS else self.cell(row, col))
                         for col in columns}
                writer.writerow([cells[RENAMED_INDEX_SETTINGS.get(col, col)]
                                 for col in header])

        if self._base_config is not None:
            with open(config_snapshot_path(csv_path), "w", encoding="utf-8") as fh:
                json.dump(self._base_config, fh, indent=2)

        return csv_path

    @classmethod
    def load(cls, csv_path: str) -> "BatchModel":
        """Read a batch back, resolving paths and its config snapshot: its own
        ``<csv name>.config.json``; for a batch saved before eubi-bridge 0.3.3 the
        folder's shared ``batch_config.json``, but only when it was written with this
        CSV (decision E-4): else it belongs to a batch saved later in the folder, and
        the rows use the current settings. ``snapshot_path`` names the file applied,
        ``snapshot_note`` why one was not."""
        csv_path = os.path.abspath(csv_path)
        base_dir = os.path.dirname(csv_path)

        model = cls()
        with open(csv_path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            names = _renamed_columns(reader.fieldnames or [])
            for i, raw in enumerate(reader, start=1):
                row = {names[k]: v for k, v in raw.items()
                       if k in names and v not in (None, "")}
                _merge_index_columns(row, raw, where=f"{csv_path}, row {i}: ")
                for col in _PATH_COLUMNS:
                    if row.get(col):
                        row[col] = _absolutise(row[col], base_dir)
                row[_EXPLICIT] = {k for k in row if k not in _PATH_COLUMNS}
                model._rows.append(row)

        own = config_snapshot_path(csv_path)
        shared = os.path.join(base_dir, CONFIG_SNAPSHOT_NAME)
        snapshot = None
        if os.path.exists(own):
            snapshot = own
        elif os.path.exists(shared):
            gap = os.path.getmtime(shared) - os.path.getmtime(csv_path)
            if abs(gap) <= SAVED_TOGETHER_S:
                snapshot = shared
            else:
                from datetime import datetime

                def when(path):
                    return datetime.fromtimestamp(os.path.getmtime(path)).strftime(
                        "%Y-%m-%d %H:%M")
                model.snapshot_note = (
                    f"{CONFIG_SNAPSHOT_NAME} in this folder was written {when(shared)}, "
                    f"not with {os.path.basename(csv_path)} ({when(csv_path)}): it holds "
                    f"the settings of another batch saved in this folder, so the rows use "
                    f"the current settings. Save the batch again to keep its settings "
                    f"with it ({os.path.basename(own)}).")
        if snapshot is not None:
            with open(snapshot, encoding="utf-8") as fh:
                model._base_config = _renamed_snapshot(json.load(fh))
            model.snapshot_path = snapshot

        return model


# ── selections ────────────────────────────────────────────────────────────────

_PLATE_WHOLE = "a plate is written whole: its row is not expanded"
_REGION_ON_PLATE = ("a plate is written whole: a region is not set on it (decision "
                    "E-11); set its row's 'Write as NGFF plate' to off to crop its "
                    "images, each written as a store of its own")

#: the index options a row selects its file's images by (they name what it writes)
_SELECTORS = tuple(k for k in WHAT_A_ROW_WRITES if k.endswith("_index"))


def _picks(value: Any) -> set | None:
    """The positions an index cell picks, or None for all of them."""
    if is_blank_cell(value) or str(value).strip().lower() in ("all", "none"):
        return None
    if isinstance(value, (list, tuple)):
        return {int(v) for v in value}
    try:
        return {int(float(v)) for v in str(value).split(",") if v.strip()}
    except ValueError:
        return None                       # reported by the conversion's own check


def _same_place(path: str) -> str:
    """*path* as the duplicate check compares it: absolute, case as the OS compares it
    (Windows ignores case), either separator; a blank stays blank (s3:// kept as is)."""
    if not path or "://" in path:
        return path
    return os.path.normcase(os.path.abspath(os.path.expanduser(path)))


def _selections_overlap(a: dict, b: dict, base: dict) -> bool:
    """True when rows *a* and *b* (of one file) pick at least one image in common:
    every index option they select by shares a position (a blank cell is the
    config's choice)."""
    for key in _SELECTORS:
        left = _picks(a.get(key) if key in a else base.get(key))
        right = _picks(b.get(key) if key in b else base.get(key))
        if left is not None and right is not None and not left & right:
            return False
    return True


# ── path helpers ──────────────────────────────────────────────────────────────

def _relativise(path: Any, base_dir: str) -> Any:
    """Make *path* relative to *base_dir*, but only when it sits underneath it.

    A self-contained batch folder (CSV next to its data) stays portable.  Data
    living elsewhere keeps an absolute path rather than growing a ``../../..``
    chain that is both unreadable and fragile if the batch folder moves.
    """
    if not path or not isinstance(path, str):
        return path
    try:
        rel = os.path.relpath(path, base_dir)
    except ValueError:
        # Different drive on Windows, where an absolute path is still valid.
        return path
    if rel.startswith(os.pardir):
        return path
    return rel.replace(os.sep, "/")


def _absolutise(path: str, base_dir: str) -> str:
    return path if os.path.isabs(path) else os.path.normpath(
        os.path.join(base_dir, path))


# ── aggregative guard ─────────────────────────────────────────────────────────

def can_batch(ui_config: dict) -> tuple[bool, str]:
    """Whether the current GUI settings describe a batchable conversion.

    Everything is batchable now that a table carries ``aggregative_group``:
    rows sharing a group are concatenated, blank ones convert on their own.
    Kept as a seam so a future non-batchable setting has somewhere to report
    itself, rather than the callers having to grow a new check.
    """
    return True, ""

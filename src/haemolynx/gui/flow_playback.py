"""Simulated flow over time, read back onto the network: pure, no Qt.

A Circulatory Autogen (CA) run of a vessel array written by
:mod:`haemolynx.graph.ca_vessel_array` gives each module's flow over time.
Saved as one long CSV -- one row per time and vessel -- it is read here into
a time x branch array, so the viewer's time slider only looks a row up.

Each row names its vessel either by HaemoLynx branch ID (a ``branch_id``
column, ``+``-joined IDs allowed) or by CA module name (``name``/``vessel``/
``module``), which the vessel array's ``branch_ids`` column maps back to the
branches it stands for: every branch of a merged chain carries its module's
flow. Junction modules map to no branch and are skipped.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

__all__ = [
    "FLOW_PLAYBACK_COLUMN",
    "FLOW_PLAYBACK_LOG_COLUMN",
    "FLOW_PLAYBACK_SIGNED_COLUMN",
    "FlowSeries",
    "TIME_COLUMNS",
    "ID_COLUMNS",
    "NAME_COLUMNS",
    "FLOW_COLUMNS",
    "read_flow_timeseries",
    "segment_values",
]

#: The vessels layer's feature columns the playback writes: |flow|, which it
#: colours by, and the signed flow (positive along the CA module's own
#: direction), for hover.
FLOW_PLAYBACK_COLUMN = "ca_flow_abs"
FLOW_PLAYBACK_SIGNED_COLUMN = "ca_flow"
FLOW_PLAYBACK_LOG_COLUMN = "ca_flow_log10"

#: The colour range's percentiles of |flow| over the whole run. A run's
#: start-up transient and the instants its boundary pressures step give a few
#: flows far above the rest; a min-to-max range would put every other vessel
#: in the bottom sliver of the colour map.
LIMIT_PERCENTILES = (0.5, 99.9)

#: Accepted headers, matched without case, spaces or underscores.
TIME_COLUMNS = ("time", "t", "time_s", "times")
ID_COLUMNS = ("branch_id", "branch_ids", "branchid")
NAME_COLUMNS = ("name", "vessel", "vessel_name", "module", "variable_vessel")
FLOW_COLUMNS = ("flow", "flow_rate", "q", "v", "value", "flow_um3_per_s", "flow_m3_s")


def _norm(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def _pick(columns: Sequence[str], wanted: Sequence[str], given: str | None) -> str | None:
    if given:
        if given not in columns:
            raise ValueError(f"No column {given!r} in the file; it has {', '.join(columns)}.")
        return given
    by_norm = {_norm(c): c for c in columns}
    for name in wanted:
        if _norm(name) in by_norm:
            return by_norm[_norm(name)]
    return None


@dataclass(frozen=True)
class FlowSeries:
    """Flow per time step and branch: ``flows[t, j]`` is branch
    ``branch_ids[j]``'s flow at ``times[t]`` (NaN where the file has none)."""

    times: np.ndarray
    branch_ids: np.ndarray
    flows: np.ndarray
    flow_column: str
    unmatched_names: tuple[str, ...] = ()

    @property
    def steps(self) -> int:
        return int(self.times.size)

    def abs_limits(self, log: bool = False) -> tuple[float, float] | None:
        """One colour range for the whole run, so moving the slider does not
        re-stretch it: |flow|'s LIMIT_PERCENTILES over every step and branch
        (min and max for a run of a few values), as log10 with *log*. None
        when there is no finite flow (no nonzero flow with *log*)."""
        values = np.abs(self.flows[np.isfinite(self.flows)])
        if log:
            values = np.log10(values[values > 0])
        if values.size == 0:
            return None
        if values.size >= 1000:
            low, high = (float(v) for v in np.percentile(values, LIMIT_PERCENTILES))
        else:
            low, high = float(values.min()), float(values.max())
        return (low, high) if high > low else (low, low + 1.0)

    def at(self, step: int) -> np.ndarray:
        return self.flows[int(np.clip(step, 0, self.steps - 1))]


def _vessel_array_map(path: Path | str) -> dict[str, list[int]]:
    from haemolynx.graph.ca_vessel_array import read_vessel_array_map

    return read_vessel_array_map(path)


def _ids(text: object) -> list[int]:
    out = []
    for part in str(text).replace(",", "+").replace(" ", "+").split("+"):
        part = part.strip()
        if part:
            out.append(int(float(part)))
    return out


def read_flow_timeseries(
    csv_path: Path | str,
    vessel_array: Path | str | Mapping[str, Sequence[int]] | None = None,
    *,
    time_column: str | None = None,
    id_column: str | None = None,
    flow_column: str | None = None,
) -> FlowSeries:
    """Read a long CSV of flow over time into a :class:`FlowSeries`.

    Columns are found by name (:data:`TIME_COLUMNS`, :data:`ID_COLUMNS` or
    :data:`NAME_COLUMNS`, :data:`FLOW_COLUMNS`) unless named. A file naming
    vessels by CA module needs *vessel_array* (its path, or name -> branch
    IDs). A CA name may carry a variable after a slash (``P_V41/v``); the
    part before it is the module. Raises ValueError for a file it cannot
    read that way.
    """
    import pandas as pd

    frame = pd.read_csv(csv_path)
    columns = [str(c) for c in frame.columns]
    t_col = _pick(columns, TIME_COLUMNS, time_column)
    if t_col is None:
        raise ValueError(f"No time column; expected one of {', '.join(TIME_COLUMNS)}.")
    q_col = _pick(columns, FLOW_COLUMNS, flow_column)
    if q_col is None:
        raise ValueError(f"No flow column; expected one of {', '.join(FLOW_COLUMNS)}.")
    by_id = _pick(columns, ID_COLUMNS, id_column)
    by_name = None if by_id else _pick(columns, NAME_COLUMNS, id_column)
    if by_id is None and by_name is None:
        raise ValueError(
            "No vessel column; expected a branch ID column "
            f"({', '.join(ID_COLUMNS)}) or a CA name column ({', '.join(NAME_COLUMNS)})."
        )

    times_all = pd.to_numeric(frame[t_col], errors="coerce").to_numpy(dtype=float)
    flows_all = pd.to_numeric(frame[q_col], errors="coerce").to_numpy(dtype=float)

    unmatched: list[str] = []
    if by_id is not None:
        keys = frame[by_id].astype(str).to_numpy()
        lookup = {k: _ids(k) for k in pd.unique(keys)}
    else:
        if vessel_array is None:
            raise ValueError("The file names CA modules: give the vessel array it was run from.")
        mapping = (
            dict(vessel_array) if isinstance(vessel_array, Mapping)
            else _vessel_array_map(vessel_array)
        )
        keys = frame[by_name].astype(str).str.split("/").str[0].str.strip().to_numpy()
        lookup = {}
        for k in pd.unique(keys):
            if k in mapping:
                lookup[k] = list(mapping[k])
            else:
                lookup[k] = []
                unmatched.append(k)

    times = np.unique(times_all[np.isfinite(times_all)])
    branch_ids = np.asarray(sorted({b for ids in lookup.values() for b in ids}), dtype=int)
    flows = np.full((times.size, branch_ids.size), np.nan)
    if times.size and branch_ids.size:
        # Every row spread over its key's branches without a loop over keys
        # (a long file holds millions of rows).
        col_of = {b: j for j, b in enumerate(branch_ids)}
        codes, uniques = pd.factorize(keys)
        per_key = [[col_of[b] for b in lookup[k]] for k in uniques]
        counts = np.asarray([len(c) for c in per_key], dtype=int)
        offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))
        flat_cols = np.asarray([c for cols in per_key for c in cols], dtype=int)
        rows = np.nonzero(np.isfinite(times_all) & (codes >= 0))[0]
        reps = counts[codes[rows]]
        row_rep = np.repeat(rows, reps)
        starts = np.repeat(np.cumsum(reps) - reps, reps)
        within = np.arange(row_rep.size) - starts
        cols = flat_cols[offsets[codes[row_rep]] + within]
        t_index = np.searchsorted(times, times_all[row_rep])
        flows[t_index, cols] = flows_all[row_rep]
    return FlowSeries(
        times=times,
        branch_ids=branch_ids,
        flows=flows,
        flow_column=q_col,
        unmatched_names=tuple(sorted(unmatched)),
    )


def segment_values(series: FlowSeries, step: int, segment_edge_index: Sequence[int]) -> np.ndarray:
    """The flow at *step* for each drawn segment, by the segment's branch
    (its ``edge_index``); NaN for a branch the series does not hold."""
    edge = np.asarray(segment_edge_index, dtype=int)
    if edge.size == 0:
        return np.zeros(0)
    top = int(max(edge.max(initial=0), series.branch_ids.max(initial=0))) + 1
    table = np.full(top, np.nan)
    table[series.branch_ids] = series.at(step)
    out = np.full(edge.shape, np.nan)
    inside = (edge >= 0) & (edge < top)
    out[inside] = table[edge[inside]]
    return out

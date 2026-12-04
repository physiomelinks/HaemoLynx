"""Simulated flow over time read back onto the network (gui/flow_playback.py)."""
from __future__ import annotations

import csv

import numpy as np
import pytest

from haemolynx.gui.flow_playback import FlowSeries, read_flow_timeseries, segment_values


def write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_long_csv_by_branch_id(tmp_path):
    # Rows in any order, one per time and branch; a merged chain's IDs joined by +.
    path = write(tmp_path / "flows.csv", ["Time", "Branch ID", "Flow"], [
        [0.1, "3", 5.0], [0.0, "3", 4.0], [0.0, "1+8", -2.0], [0.1, "1+8", -1.0],
    ])
    series = read_flow_timeseries(path)
    assert series.times.tolist() == [0.0, 0.1]
    assert series.branch_ids.tolist() == [1, 3, 8]
    assert series.flows.tolist() == [[-2.0, 4.0, -2.0], [-1.0, 5.0, -1.0]]
    assert series.flow_column == "Flow"
    assert series.abs_limits() == (1.0, 5.0)


def test_ca_names_map_through_the_vessel_array(tmp_path):
    array = write(tmp_path / "net_vessel_array.csv",
                  ["name", "BC_type", "vessel_type", "inp_vessels", "out_vessels", "branch_ids"], [
                      ["inlet_V0", "pp_H1", "x", "", "J1", "0"],
                      ["P_V1", "pp_H3L_H1R", "x", "J1", "J4", "1+8"],
                      ["J1", "vv_junction", "x", "inlet_V0", "P_V1", ""],
                  ])
    flows = write(tmp_path / "flows.csv", ["t", "vessel", "q"], [
        [0, "inlet_V0/v", 3.0], [0, "P_V1/v", 2.0], [0, "J1/u", 99.0], [0, "ghost", 1.0],
        [1, "inlet_V0/v", 4.0], [1, "P_V1/v", 1.0],
    ])
    series = read_flow_timeseries(flows, array)
    assert series.branch_ids.tolist() == [0, 1, 8]
    assert series.flows.tolist() == [[3.0, 2.0, 2.0], [4.0, 1.0, 1.0]]
    # A junction maps to no branch; a name the array lacks is reported.
    assert series.unmatched_names == ("ghost",)


def test_missing_values_are_nan_not_zero(tmp_path):
    path = write(tmp_path / "flows.csv", ["time", "branch_id", "flow"], [
        [0, 1, 1.0], [1, 2, 2.0],
    ])
    series = read_flow_timeseries(path)
    assert np.isnan(series.flows[0, 1]) and np.isnan(series.flows[1, 0])


@pytest.mark.parametrize("header, match", [
    (["branch_id", "flow"], "time"),
    (["time", "branch_id"], "flow"),
    (["time", "pressure", "flow"], "vessel column"),
])
def test_unreadable_files_say_why(tmp_path, header, match):
    path = write(tmp_path / "flows.csv", header, [[0] * len(header)])
    with pytest.raises(ValueError, match=match):
        read_flow_timeseries(path)


def test_names_without_a_vessel_array_are_refused(tmp_path):
    path = write(tmp_path / "flows.csv", ["time", "name", "flow"], [[0, "P_V1", 1.0]])
    with pytest.raises(ValueError, match="vessel array"):
        read_flow_timeseries(path)


def test_segment_values_follow_each_segments_branch():
    series = FlowSeries(
        times=np.array([0.0, 1.0]), branch_ids=np.array([2, 5]),
        flows=np.array([[1.0, -3.0], [2.0, -4.0]]), flow_column="flow",
    )
    # Three segments of branch 5, one of 2, one of a branch with no flow.
    values = segment_values(series, 1, [5, 5, 2, 7, 5])
    np.testing.assert_array_equal(values[[0, 1, 2, 4]], [-4.0, -4.0, 2.0, -4.0])
    assert np.isnan(values[3])
    # A step past the end reads the last.
    assert segment_values(series, 9, [2]).tolist() == [2.0]


def test_colour_range_ignores_a_few_extreme_flows():
    # 2000 ordinary flows of 1-100 and a start-up spike of 1e9 in one vessel.
    flows = np.tile(np.linspace(1.0, 100.0, 20), (100, 1))
    flows[0, 0] = 1e9
    series = FlowSeries(
        times=np.arange(100.0), branch_ids=np.arange(20), flows=flows,
        flow_column="flow", unmatched_names=[],
    )
    low, high = series.abs_limits()
    assert low == pytest.approx(1.0) and high == pytest.approx(100.0)
    log_low, log_high = series.abs_limits(log=True)
    assert log_low == pytest.approx(0.0) and log_high == pytest.approx(2.0)

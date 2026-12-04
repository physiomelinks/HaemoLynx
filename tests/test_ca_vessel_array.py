"""Connectivity CSV -> Circulatory Autogen vessel array (graph/ca_vessel_array.py)."""
from __future__ import annotations

import csv
import re

import pytest

from haemolynx.graph.ca_vessel_array import (
    BOUNDARY_STUB_LENGTH_UM,
    CA_EXTRA_COLUMNS,
    CA_VESSEL_ARRAY_COLUMNS,
    ca_vessel_array_from_connectivity_csv,
    ca_vessel_array_rows,
    module_set,
    read_vessel_array_map,
    write_ca_vessel_array,
)
from haemolynx.graph.connectivity import CONNECTIVITY_COLUMNS


def row(bid, start, end, notes="", length=10.0, diameter=5.0, order="B01"):
    """One connectivity-CSV row, as the Export tab writes it."""
    cells = dict.fromkeys(CONNECTIVITY_COLUMNS, "")
    cells.update({
        "Branch ID": str(bid),
        "From node ID": "" if start is None else str(start),
        "To node ID": "" if end is None else str(end),
        "Branch order": order,
        "Length (um)": str(length),
        "Diameter (um)": str(diameter),
        "Notes": notes,
    })
    return cells


def diamond():
    """Inlet 0 -> junction 1 -> {2, 3} -> junction 4 -> outlet 5."""
    return [
        row(0, None, 1, "Inlet"),
        row(1, 1, 4, diameter=6.0),
        row(2, 1, 4, diameter=4.0, length=20.0),
        row(5, 4, None, "Outlet"),
    ]


def by_name(result):
    return {r["name"]: r for r in result.rows}


def assert_bond_graph(result):
    """P-V alternation and port bookkeeping: vessels (pp*) join only
    junctions (vv_junction) and junctions only vessels; a junction's inputs
    enter its ports 1, 2 and its outputs leave by 3, 4, in listed order, and
    every vessel's BC_type names the same ports."""
    rows = by_name(result)
    for r in result.rows:
        for col in ("inp_vessels", "out_vessels"):
            for other in r[col].split():
                assert other in rows, f"{r['name']} names missing {other}"
                up, down = (other, r["name"]) if col == "inp_vessels" else (r["name"], other)
                # The upstream module's exit kind (BC_type's 2nd letter) meets
                # the downstream one's entrance kind (1st letter): P-V only.
                assert rows[up]["BC_type"][1] != rows[down]["BC_type"][0], (up, down)
                assert r["name"] in rows[other]["out_vessels" if col == "inp_vessels" else "inp_vessels"].split()
    for j in (r for r in result.rows if r["BC_type"] == "vv_junction"):
        for port, name in enumerate(j["inp_vessels"].split(), start=1):
            bc = rows[name]["BC_type"]
            assert re.search(rf"H{port}R?$", bc), (j["name"], name, bc)
        for port, name in enumerate(j["out_vessels"].split(), start=3):
            bc = rows[name]["BC_type"]
            assert re.match(rf"pp_H{port}(L|$)", bc), (j["name"], name, bc)


def test_diamond_ports_and_modules():
    result = ca_vessel_array_rows(diamond())
    rows = by_name(result)
    assert not result.problems
    assert set(rows) == {"inlet_V0", "P_V1", "P_V2", "outlet_V5", "J1", "J4"}
    assert rows["inlet_V0"]["BC_type"] == "pp_H1"
    assert rows["inlet_V0"]["vessel_type"] == "capillary_H_D_um_scaled_4phase_inlet"
    assert rows["P_V1"]["BC_type"] == "pp_H3L_H1R"
    assert rows["P_V2"]["BC_type"] == "pp_H4L_H2R"
    assert rows["P_V1"]["vessel_type"] == "capillary_H_D_um_scaled"
    assert rows["outlet_V5"]["BC_type"] == "pp_H3"
    assert rows["outlet_V5"]["vessel_type"] == "capillary_H_D_um_scaled_4phase_outlet"
    assert (rows["J1"]["inp_vessels"], rows["J1"]["out_vessels"]) == ("inlet_V0", "P_V1 P_V2")
    assert (rows["J4"]["inp_vessels"], rows["J4"]["out_vessels"]) == ("P_V1 P_V2", "outlet_V5")
    assert rows["J1"]["BC_type"] == "vv_junction"
    assert rows["J1"]["vessel_type"] == "capillary_H_D_um_scaled_leak_proof"
    assert rows["J1"]["node_id"] == "1"
    # Vessels first, in the CSV's order, then junctions.
    assert [r["name"] for r in result.rows][:4] == ["inlet_V0", "P_V1", "P_V2", "outlet_V5"]
    assert_bond_graph(result)


def test_pericytes_go_on_every_vessel_leaving_a_junction_but_boundaries():
    result = ca_vessel_array_rows(diamond(), pericytes=True)
    rows = by_name(result)
    assert {n for n, r in rows.items() if "pericyte" in r["vessel_type"]} == {"PB_V1", "PB_V2"}
    assert rows["PB_V1"]["BC_type"] == "pp_H3L_H1R"
    assert rows["PB_V2"]["BC_type"] == "pp_H4L_H2R"
    assert rows["PB_V1"]["vessel_type"] == "capillary_H_D_pericyte_stall_Neut_um"
    assert rows["inlet_V0"]["vessel_type"].endswith("4phase_inlet")
    # The outlet leaves a junction too, but keeps its boundary module.
    assert rows["outlet_V5"]["vessel_type"].endswith("4phase_outlet")
    assert result.outlet_pericytes_skipped == [5]
    assert rows["outlet_V5"]["haemolynx_note"] == "outlet:no_pericyte_module"
    assert result.pericytes == 2
    assert_bond_graph(result)


def test_a_node_with_one_vessel_in_and_one_out_is_merged():
    # Radii 3.0 and 3.04 um: under the 0.1 um step, so one vessel.
    rows = [
        row(0, None, 1, "Inlet"),
        row(1, 1, 7, length=30.0, diameter=6.0),
        row(8, 7, 4, length=10.0, diameter=6.08),  # 7 is a pass-through
        row(2, 1, 4),
        row(5, 4, None, "Outlet"),
    ]
    result = ca_vessel_array_rows(rows)
    merged = by_name(result)["P_V1"]
    assert merged["branch_ids"] == "1+8"
    assert merged["BC_type"] == "pp_H3L_H1R"
    assert merged["from_node"] == "1" and merged["to_node"] == "4"
    assert float(merged["length_um"]) == 40.0
    # Equal Poiseuille resistance: L / D**4 summed.
    expected = (40.0 / (30.0 / 6.0**4 + 10.0 / 6.08**4)) ** 0.25
    assert float(merged["diameter_um"]) == pytest.approx(expected, abs=1e-3)
    assert "J7" not in by_name(result)
    assert [1, 8] in result.merged
    assert result.radius_steps == 0
    assert_bond_graph(result)


def test_a_radius_step_keeps_the_vessels_apart_joined_pp_vp():
    # 1 -> 8 -> 9 through pass-through nodes 7 and 6: radii 3.0, 1.5, 1.45.
    rows = [
        row(0, None, 1, "Inlet"),
        row(1, 1, 7, diameter=6.0),
        row(8, 7, 6, diameter=3.0),
        row(9, 6, 4, diameter=2.9),
        row(2, 1, 4),
        row(5, 4, None, "Outlet"),
    ]
    result = ca_vessel_array_rows(rows, pericytes=True)
    rows_ = by_name(result)
    assert not result.problems
    # The first part leaves junction 1 by port 3 as a PP (the pericyte);
    # the rest, one vessel under the step, enters junction 4 as a VP.
    assert rows_["PB_V1"]["BC_type"] == "pp_H3"
    assert rows_["PB_V1"]["out_vessels"] == "P_V8"
    assert rows_["P_V8"]["BC_type"] == "vp_H1"
    assert rows_["P_V8"]["vessel_type"] == "capillary_H_D_um_scaled"
    assert rows_["P_V8"]["inp_vessels"] == "PB_V1"
    assert rows_["P_V8"]["branch_ids"] == "8+9"
    assert rows_["P_V8"]["haemolynx_note"] == "radius_step"
    assert rows_["J4"]["inp_vessels"] == "P_V8 PB_V2"
    assert rows_["J1"]["out_vessels"] == "PB_V1 PB_V2"
    assert result.radius_steps == 1
    assert "1 radius steps kept as PP-VP joins" in result.summary()
    assert_bond_graph(result)
    # PP then VP, never P-P or V-V.
    assert [rows_[n]["BC_type"][:2] for n in ("J1", "PB_V1", "P_V8", "J4")] == ["vv", "pp", "vp", "vv"]


def test_a_radius_step_on_an_inlet_chain():
    rows = [
        row(0, None, 7, "Inlet", diameter=8.0),
        row(3, 7, 1, diameter=5.0),
        row(1, 1, 4), row(2, 1, 4),
        row(5, 4, None, "Outlet"),
    ]
    result = ca_vessel_array_rows(rows)
    rows_ = by_name(result)
    assert rows_["inlet_V0"]["BC_type"] == "pp"
    assert rows_["inlet_V0"]["vessel_type"].endswith("4phase_inlet")
    assert rows_["P_V3"]["BC_type"] == "vp_H1"
    assert rows_["J1"]["inp_vessels"] == "P_V3"
    assert_bond_graph(result)


def test_two_radius_steps_make_a_vp_after_a_vp():
    rows = [
        row(0, None, 1, "Inlet"),
        row(1, 1, 7, diameter=6.0), row(8, 7, 6, diameter=5.0), row(9, 6, 4, diameter=4.0),
        row(2, 1, 4),
        row(5, 4, None, "Outlet"),
    ]
    result = ca_vessel_array_rows(rows)
    rows_ = by_name(result)
    assert [rows_[n]["BC_type"] for n in ("P_V1", "P_V8", "P_V9")] == ["pp_H3", "vp", "vp_H1"]
    assert (rows_["P_V8"]["inp_vessels"], rows_["P_V8"]["out_vessels"]) == ("P_V1", "P_V9")
    assert_bond_graph(result)


def test_an_outlet_chain_is_merged_across_a_radius_step():
    # The outlet module has no VP form, so a step on the way out is merged.
    rows = diamond()[:3] + [
        row(5, 4, 7, "", diameter=5.0),
        row(6, 7, None, "Outlet", diameter=9.0),
    ]
    result = ca_vessel_array_rows(rows)
    outlet = by_name(result)["outlet_V5"]
    assert outlet["branch_ids"] == "5+6"
    assert outlet["BC_type"] == "pp_H3"
    assert "steps_merged:outlet" in outlet["haemolynx_note"]
    assert result.steps_merged_at_outlets == [5]
    assert_bond_graph(result)


def test_pericytes_only_on_capillaries():
    rows = diamond()
    rows[1] = row(1, 1, 4, diameter=6.0, order="Art2")
    rows[2] = row(2, 1, 4, diameter=4.0, length=20.0, order="B01")
    result = ca_vessel_array_rows(rows, pericytes=True)
    rows_ = by_name(result)
    assert rows_["P_V1"]["vessel_type"] == "capillary_H_D_um_scaled"
    assert rows_["PB_V2"]["vessel_type"] == "capillary_H_D_pericyte_stall_Neut_um"
    assert result.pericytes == 1
    for order, capillary in (("B", True), ("B12", True), ("Unknown_Cap", True),
                             ("Ven1", False), ("Large_Art3", False), ("", False)):
        rows[2] = row(2, 1, 4, order=order)
        got = by_name(ca_vessel_array_rows(rows, pericytes=True))
        assert ("PB_V2" in got) is capillary, order


def test_dead_ends_hanging_loops_and_isolated_vessels_are_left_out():
    rows = diamond() + [
        row(10, 4, 11),            # dead end
        row(12, 1, 13), row(14, 13, 15), row(16, 15, 13),  # loop hung off node 1 by one vessel
        row(20, None, None, "Inlet; Outlet"),  # island: inlet straight to outlet
    ]
    result = ca_vessel_array_rows(rows)
    assert set(result.left_out) == {10, 12, 14, 16, 20}
    assert set(by_name(result)) == {"inlet_V0", "P_V1", "P_V2", "outlet_V5", "J1", "J4"}
    assert not result.problems


def test_a_vessel_listed_against_the_pressure_drop_is_turned_round():
    # Branch 2 listed 4 -> 1 would leave node 4 with nothing coming in from it
    # and node 1 with three ways out; the Poiseuille orientation puts it back.
    rows = diamond()
    rows[2] = row(2, 4, 1, diameter=4.0, length=20.0)
    result = ca_vessel_array_rows(rows)
    assert result.reversed_branches == [2]
    assert by_name(result)["P_V2"]["haemolynx_note"] == "turned_round"
    assert (by_name(result)["P_V2"]["from_node"], by_name(result)["P_V2"]["to_node"]) == ("1", "4")
    assert not result.problems
    assert_bond_graph(result)


def test_three_vessels_into_one_node_is_refused():
    rows = [
        row(0, None, 1, "Inlet"), row(1, None, 1, "Inlet"), row(2, None, 1, "Inlet"),
        row(3, 1, None, "Outlet"),
    ]
    result = ca_vessel_array_rows(rows)
    assert any("Node 1 has 3 vessel(s) in and 1 out" in p for p in result.problems)
    assert "split it in Post processing" in result.summary()


def test_an_outlet_node_where_vessels_meet_gets_a_stub():
    rows = [
        row(0, None, 1, "Inlet"),
        row(1, 1, 4, diameter=6.0, notes="Outlet"),
        row(2, 1, 4, diameter=4.0, length=20.0, notes="Outlet"),
    ]
    result = ca_vessel_array_rows(rows)
    rows_ = by_name(result)
    assert not result.problems
    stub = rows_["outlet_N4"]
    assert stub["BC_type"] == "pp_H3"
    assert stub["vessel_type"].endswith("4phase_outlet")
    assert stub["branch_ids"] == ""
    assert float(stub["length_um"]) == BOUNDARY_STUB_LENGTH_UM
    assert float(stub["diameter_um"]) == 6.0
    assert stub["haemolynx_note"] == "outlet_stub:4"
    assert rows_["J4"]["out_vessels"] == "outlet_N4"
    assert "1 boundary stubs added" in result.summary()
    assert [r["name"] for r in result.rows if r["BC_type"].startswith("pp")][-1] == "outlet_N4"
    assert_bond_graph(result)


def test_a_boundary_node_one_vessel_touches_is_its_open_end():
    # Older tab-11 tables name the inlet and outlet nodes.
    rows = [
        {"branch ID": "0", "from node": "9", "to node": "1", "note": "inlet",
         "length (um)": "5", "diameter (um)": "5"},
        {"branch ID": "1", "from node": "1", "to node": "2", "note": "",
         "length (um)": "5", "diameter (um)": "5"},
        {"branch ID": "2", "from node": "1", "to node": "2", "note": "",
         "length (um)": "5", "diameter (um)": "4"},
        {"branch ID": "3", "from node": "2", "to node": "8", "note": "outlet",
         "length (um)": "5", "diameter (um)": "5"},
    ]
    result = ca_vessel_array_rows(rows)
    names = by_name(result)
    assert not result.problems
    assert names["inlet_V0"]["inp_vessels"] == "" and names["outlet_V3"]["out_vessels"] == ""
    assert "J9" not in names and "J8" not in names
    assert_bond_graph(result)


def test_module_sets():
    assert module_set().vessel == "capillary_H_D_um_scaled"
    assert module_set(um_scaled=False).vessel == "capillary_H_D"
    with pytest.raises(ValueError, match="hematocrit"):
        module_set(hematocrit=False)
    result = ca_vessel_array_rows(diamond(), modules=module_set(um_scaled=False))
    assert {r["vessel_type"] for r in result.rows} == {"capillary_H_D"}


def test_written_file_reads_back_and_keeps_ca_columns_first(tmp_path):
    source = tmp_path / "net_connectivity.csv"
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CONNECTIVITY_COLUMNS))
        writer.writeheader()
        writer.writerows(diamond())
    result = ca_vessel_array_from_connectivity_csv(source, pericytes=True)
    target = write_ca_vessel_array(tmp_path / "net_vessel_array.csv", result)
    with target.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == CA_VESSEL_ARRAY_COLUMNS + CA_EXTRA_COLUMNS
        written = list(reader)
    # CA keeps only a cell's first word outside its name and vessel columns.
    for r in written:
        for col in CA_EXTRA_COLUMNS + ("BC_type", "vessel_type"):
            assert " " not in r[col]
    assert read_vessel_array_map(target) == {
        "inlet_V0": [0], "PB_V1": [1], "PB_V2": [2], "outlet_V5": [5], "J1": [], "J4": [],
    }


def test_command_line(tmp_path, capsys):
    from haemolynx.graph.ca_vessel_array import main

    source = tmp_path / "net_connectivity.csv"
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CONNECTIVITY_COLUMNS))
        writer.writeheader()
        writer.writerows(diamond())
    target = tmp_path / "net_vessel_array.csv"
    assert main([str(source), str(target), "--pericytes"]) == 0
    assert "2 with a pericyte" in capsys.readouterr().out
    assert "PB_V1" in read_vessel_array_map(target)
    with source.open("w", newline="", encoding="utf-8") as handle:  # three inlets into node 1
        writer = csv.DictWriter(handle, fieldnames=list(CONNECTIVITY_COLUMNS))
        writer.writeheader()
        writer.writerows([row(0, None, 1, "Inlet"), row(1, None, 1, "Inlet"),
                          row(2, None, 1, "Inlet"), row(3, 1, None, "Outlet")])
    assert main([str(source), str(tmp_path / "x.csv")]) == 1
    assert "Node 1 has 3 vessel(s) in" in capsys.readouterr().out
    assert not (tmp_path / "x.csv").exists()

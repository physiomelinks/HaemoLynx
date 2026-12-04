"""The Circulatory Autogen controls (gui/ca_tools.py) in the Export tab's
Network connectivity box: the vessel array export of the network on screen
and the flow-over-time playback on the panel's vessels layer."""
from __future__ import annotations

import csv

import numpy as np
import pytest

napari = pytest.importorskip("napari")
pytest.importorskip("magicgui")

from haemolynx.gui.ca_tools import add_ca_dock  # noqa: E402
from haemolynx.gui.flow_playback import (  # noqa: E402
    FLOW_PLAYBACK_COLUMN,
    FLOW_PLAYBACK_LOG_COLUMN,
    FLOW_PLAYBACK_SIGNED_COLUMN,
)
from haemolynx.gui.post_processing import INLET_TO_OUTLET_ONLY  # noqa: E402
from haemolynx.gui.results import VESSELS  # noqa: E402
from test_gui_post_processing_widget import _four_way_page  # noqa: E402

pytestmark = pytest.mark.gui


@pytest.fixture
def page(make_napari_viewer):
    page = _four_way_page(make_napari_viewer(), junction_correction=False)
    page.dock = page.controls.ca_controls
    return page


def _vessel_array(page, tmp_path, pericytes=False):
    c = page.controls
    c.connectivity_choice.setCurrentText(INLET_TO_OUTLET_ONLY)
    source = c.export_connectivity(tmp_path / "net_connectivity.csv")
    page.dock.pericyte_check.setChecked(pericytes)
    return page.dock.export_vessel_array(source, tmp_path / "net_vessel_array.csv")


def test_export_ca_vessel_array_from_the_exported_connectivity(page, tmp_path):
    written = _vessel_array(page, tmp_path, pericytes=True)
    with written.open(newline="", encoding="utf-8") as handle:
        rows = {r["name"]: r for r in csv.DictReader(handle)}
    # Inlet 0 -> junction 1 -> two chains (through 2 and 3) -> outlet node 4,
    # where both arrive: a stub carries the outlet. The dead end to 5 is out.
    # Every vessel is 5 um wide, so each chain is one vessel.
    assert rows["inlet_V0"]["BC_type"] == "pp_H1"
    daughters = [n for n in rows if n.startswith("PB_V")]
    assert {rows[n]["BC_type"] for n in daughters} == {"pp_H3L_H1R", "pp_H4L_H2R"}
    assert all("pericyte" in rows[n]["vessel_type"] for n in daughters)
    assert sorted(len(rows[n]["branch_ids"].split("+")) for n in daughters) == [2, 2]
    assert rows["outlet_N4"]["BC_type"] == "pp_H3"
    assert rows["J1"]["BC_type"] == rows["J4"]["BC_type"] == "vv_junction"
    status = page.dock.status.text()
    assert "Wrote" in status and "2 with a pericyte" in status


def test_unsupported_module_choice_writes_nothing(page, tmp_path):
    page.dock.ticks["hematocrit"].setChecked(False)
    assert _vessel_array(page, tmp_path) is None
    assert not (tmp_path / "net_vessel_array.csv").exists()
    assert "no bond-graph modules" in page.dock.status.text()


def test_the_dock_controls_have_hover_text(page):
    from qtpy.QtWidgets import QCheckBox, QPushButton

    dock = page.dock
    for name in ("haemolynx_ca_vessel_array_export", "haemolynx_ca_flow_playback"):
        button = dock.findChild(QPushButton, name)
        assert button is not None and button.toolTip()
    ticks = [dock.findChild(QCheckBox, f"haemolynx_ca_{k}") for k in
             ("capillary", "hematocrit", "directionality", "um_scaled")]
    assert all(t.isChecked() and t.toolTip() for t in ticks)
    assert not dock.pericyte_check.isChecked() and dock.pericyte_check.toolTip()
    assert dock.radius_step.value() == pytest.approx(0.1) and dock.radius_step.toolTip()


def test_flow_playback_colours_each_vessel_by_its_flow_at_the_slider_time(page, tmp_path):
    array = _vessel_array(page, tmp_path)
    with array.open(newline="", encoding="utf-8") as handle:
        modules = [r for r in csv.DictReader(handle) if r["branch_ids"]]
    # Module i carries flow -(i + 1) * (t + 1), named as CA names a variable.
    flows = tmp_path / "flows.csv"
    with flows.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "name", "flow"])
        for t in range(3):
            for i, m in enumerate(modules):
                writer.writerow([t * 0.5, f"{m['name']}/v", -(i + 1) * (t + 1)])

    panel = page.dock.play_flow_results(flows, array)
    assert panel is not None
    panel.timer.stop()
    layer = page.viewer.layers[VESSELS]
    # It opens on log10 |flow|; the linear colouring is one tick away.
    assert panel.log_check.isChecked()
    assert layer.metadata["haemolynx"]["colour_by"] == FLOW_PLAYBACK_LOG_COLUMN
    panel.log_check.setChecked(False)
    for t in (0, 2):
        panel.slider.setValue(t)
        expected = {
            int(b): -(i + 1) * (t + 1)
            for i, m in enumerate(modules) for b in m["branch_ids"].split("+")
        }
        edge = layer.features["edge_index"].to_numpy()
        signed = layer.features[FLOW_PLAYBACK_SIGNED_COLUMN].to_numpy()
        for e, value in zip(edge, signed):
            if int(e) in expected:
                assert value == expected[int(e)]
            else:  # the dead end, not in the array
                assert np.isnan(value)
        np.testing.assert_array_equal(
            layer.features[FLOW_PLAYBACK_COLUMN].to_numpy(), np.abs(signed)
        )
        assert panel.time_label.text().startswith(f"t = {t * 0.5:g} s")
    assert layer.metadata["haemolynx"]["colour_by"] == FLOW_PLAYBACK_COLUMN
    # One colour range for the whole run, not refitted per step.
    assert tuple(layer.edge_contrast_limits) == pytest.approx((1.0, float(len(modules) * 3)))
    assert "Playing flows.csv" in page.dock.status.text()
    assert panel.match[0] == panel.match[1] > 0


def test_play_starts_on_its_own_and_moves_at_the_set_speed(page, tmp_path):
    array = _vessel_array(page, tmp_path)
    with array.open(newline="", encoding="utf-8") as handle:
        name = next(r["name"] for r in csv.DictReader(handle) if r["branch_ids"])
    flows = tmp_path / "flows.csv"
    flows.write_text(
        "time,name,flow\n" + "".join(f"{t},{name},{t + 1}\n" for t in range(1201)),
        encoding="utf-8",
    )
    panel = page.dock.play_flow_results(flows, array)
    assert panel.timer.isActive() and panel.play_button.text() == "Pause"
    # The whole 1200 s in about 30 s by default.
    assert panel.speed.value() == pytest.approx(40.0)
    panel.timer.stop()
    panel.timer.timeout.emit()  # one 50 ms frame: 2 simulated seconds
    assert panel.slider.value() == 2
    assert panel.time_label.text().startswith("t = 2 s")
    # Dragging the time bar moves the clock with it.
    panel.slider.setValue(600)
    panel.timer.timeout.emit()
    assert panel.slider.value() == 602


def test_scale_bar_labels_the_colour_range_in_flow_units(page, tmp_path):
    array = _vessel_array(page, tmp_path)
    with array.open(newline="", encoding="utf-8") as handle:
        names = [r["name"] for r in csv.DictReader(handle) if r["branch_ids"]]
    flows = tmp_path / "flows.csv"
    flows.write_text(
        "time,name,flow\n" + "".join(f"0,{n},{10 ** (i % 3 + 1)}\n" for i, n in enumerate(names)),
        encoding="utf-8",
    )
    panel = page.dock.play_flow_results(flows, array)
    panel.timer.stop()
    texts = [label.text() for label in panel.scale_labels]
    assert texts[0] == "10" and texts[2] == "1e+03"  # log colour: back in flow units
    panel.log_check.setChecked(False)
    texts = [label.text() for label in panel.scale_labels]
    assert texts[0] == "10" and texts[1] == "505" and texts[2] == "1e+03"


def test_results_for_another_network_say_so(page, tmp_path):
    flows = tmp_path / "flows.csv"
    flows.write_text("time,branch_id,flow\n0,900,1.0\n0,901,2.0\n", encoding="utf-8")
    panel = page.dock.play_flow_results(flows)
    panel.timer.stop()
    assert panel.match == (0, 2)
    assert "not the network" in panel.match_label.text()
    assert "not the network that was simulated" in page.dock.status.text()


def test_flow_playback_reports_an_unreadable_file(page, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    assert page.dock.play_flow_results(bad) is None
    assert "Could not read" in page.dock.status.text()


def test_one_click_export_of_the_network_on_screen(page, tmp_path):
    page.controls.connectivity_choice.setCurrentText(INLET_TO_OUTLET_ONLY)
    written = page.dock.export_network_on_screen(tmp_path / "net_vessel_array.csv")
    assert written == tmp_path / "net_vessel_array.csv"
    # Its connectivity CSV is written beside it, from the network on screen.
    assert (tmp_path / "net_connectivity.csv").exists()
    with written.open(newline="", encoding="utf-8") as handle:
        names = {r["name"] for r in csv.DictReader(handle)}
    assert {"inlet_V0", "J1", "J4", "outlet_N4"} <= names
    assert "Wrote" in page.dock.status.text()


def test_the_controls_sit_in_the_export_tabs_connectivity_box(make_napari_viewer):
    from qtpy.QtWidgets import QGroupBox, QPushButton, QTabWidget

    from haemolynx.gui._widget import settings_widget

    panel = settings_widget(napari_viewer=make_napari_viewer())
    tabs = panel.findChild(QTabWidget)
    box = panel.findChild(QGroupBox, "haemolynx_connectivity_box")
    export_page = next(
        tabs.widget(i) for i in range(tabs.count()) if tabs.tabText(i) == "10. Export"
    )
    assert export_page.isAncestorOf(box)
    for name in ("haemolynx_ca_vessel_array_export", "haemolynx_ca_flow_playback"):
        assert box.isAncestorOf(panel.findChild(QPushButton, name))


def test_one_click_export_before_a_run_writes_nothing(make_napari_viewer, tmp_path):
    from types import SimpleNamespace

    from haemolynx.gui._widget import _post_processing_controls

    controls = _post_processing_controls(
        make_napari_viewer(), SimpleNamespace(value=""), results=lambda: None,
        boundary_roles=lambda: {}, regenerate=lambda graph, stop_after=None: True,
        running=lambda: False,
    )
    assert controls.ca_controls.export_network_on_screen(tmp_path / "x_vessel_array.csv") is None
    assert not (tmp_path / "x_vessel_array.csv").exists()
    assert "Nothing to export yet" in controls.ca_controls.status.text()


def test_the_console_dock_still_opens(make_napari_viewer):
    dock = add_ca_dock(make_napari_viewer())
    assert dock.export_button.text() == "Export CA vessel array..."


def test_flow_playback_without_vessels_says_so(make_napari_viewer, tmp_path):
    dock = add_ca_dock(make_napari_viewer())
    flows = tmp_path / "flows.csv"
    flows.write_text("time,branch_id,flow\n0,1,2.0\n", encoding="utf-8")
    assert dock.play_flow_results(flows) is None
    assert "no vessels layer" in dock.status.text()


def test_time_and_colour_bar_sit_on_the_canvas_bottom_right(page, tmp_path):
    array = _vessel_array(page, tmp_path)
    with array.open(newline="", encoding="utf-8") as handle:
        name = next(r["name"] for r in csv.DictReader(handle) if r["branch_ids"])
    flows = tmp_path / "flows.csv"
    flows.write_text(f"time,name,flow\n0,{name},1\n1,{name},2\n", encoding="utf-8")
    panel = page.dock.play_flow_results(flows, array)
    panel.timer.stop()
    overlay = panel.overlay
    assert overlay is not None
    assert overlay.isAncestorOf(panel.time_label)
    assert overlay.isAncestorOf(panel.scale_labels[0])
    assert not panel.isAncestorOf(panel.time_label)
    canvas = page.viewer.window._qt_viewer.canvas.native
    canvas.resize(800, 600)
    overlay.place()
    box, area = overlay.geometry(), canvas.geometry()
    assert box.right() <= area.right() and area.right() - box.right() < 40
    assert box.bottom() <= area.bottom() and area.bottom() - box.bottom() < 40
    # A second playback replaces the box rather than stacking another.
    again = page.dock.play_flow_results(flows, array)
    again.timer.stop()
    assert page.viewer._haemolynx_flow_overlay is again.overlay


def test_vessels_without_simulated_flow_are_hidden_until_unticked(page, tmp_path):
    array = _vessel_array(page, tmp_path)
    with array.open(newline="", encoding="utf-8") as handle:
        modules = [r for r in csv.DictReader(handle) if r["branch_ids"]]
    flows = tmp_path / "flows.csv"
    flows.write_text(
        "time,name,flow\n" + "".join(f"0,{m['name']},{i + 1}\n" for i, m in enumerate(modules)),
        encoding="utf-8",
    )
    panel = page.dock.play_flow_results(flows, array)
    panel.timer.stop()
    layer = page.viewer.layers[VESSELS]
    simulated = {int(b) for m in modules for b in m["branch_ids"].split("+")}
    edge = layer.features["edge_index"].to_numpy().astype(int)
    off = np.array([e not in simulated for e in edge])
    assert off.any() and (~off).any()  # the dead end is not simulated
    alpha = np.asarray(layer.edge_color)[:, 3]
    assert np.all(alpha[off] == 0) and np.all(alpha[~off] > 0)
    panel.simulated_check.setChecked(False)
    assert np.all(np.asarray(layer.edge_color)[:, 3] > 0)

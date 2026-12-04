"""Circulatory Autogen tools as a dock of their own: export a CA vessel array
from a connectivity CSV, and play a CA run's flow over time on the vessels.

Stands apart from the panel (nothing in ``_widget.py`` changes): it reads the
panel's vessels layer and colours it through the panel's own colouring.
Open it from napari's console (Window > Console)::

    from haemolynx.gui.ca_tools import add_ca_dock
    add_ca_dock(viewer)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Mapping

__all__ = ["add_ca_dock", "apply_flow_playback_step", "ca_export_controls", "open_flow_playback"]

logger = logging.getLogger(__name__)

#: Hover text for the dock's controls.
TOOLTIPS = {
    "modules": (
        "Which Circulatory Autogen vessel modules the vessel array uses: "
        "capillaries carrying haematocrit, with flow direction, in micrometre "
        "units. Only combinations with modules are accepted"
    ),
    "pericytes": (
        "Make every capillary leaving a junction a pericyte vessel. Inlet and "
        "outlet vessels, arterioles and venules get none"
    ),
    "radius_step": (
        "Vessels joined end to end whose radii differ by this much or more stay "
        "separate, joined pressure to flow; smaller differences are merged"
    ),
    "export": (
        "Turn a connectivity CSV into a Circulatory Autogen vessel array: each "
        "vessel a pressure module, each junction a flow module, every row "
        "keeping its branchIDs so results can be loaded back"
    ),
    "play": (
        "Load a simulation's flow over time, one row per time and vessel, and "
        "colour the vessels by their flow with a time slider"
    ),
    "slider": "Simulation time: drag to colour each vessel by its flow at that time",
    "play_button": "Step through the simulation's time points, colouring each vessel by its flow",
    "log": "Colour by log10 |flow|: flows span orders of magnitude, so on a linear scale most vessels share one colour",
    "speed": "Playback speed: simulated seconds shown per real second",
    "simulated_only": "Hide the vessels the simulation has no flow for (dead ends, branches outside the inlet-to-outlet network); untick to show them in grey",
}


def apply_flow_playback_step(
    layer, series, step: int, limits, log: bool = False, simulated_only: bool = False
) -> None:
    """Colour the vessels *layer* by simulated |flow| (log10 |flow| with
    *log*) at time *step* of *series* (``gui.flow_playback.FlowSeries``), one
    range over the whole run. The Z-depth filter's full cache takes the step too, as a sweep's
    grid point does, or the next depth change would put the old one back."""
    import numpy as np

    from haemolynx.gui._widget import OURS, _colour_layer
    from haemolynx.gui.flow_playback import (
        FLOW_PLAYBACK_COLUMN,
        FLOW_PLAYBACK_LOG_COLUMN,
        FLOW_PLAYBACK_SIGNED_COLUMN,
        segment_values,
    )

    def with_step(features) -> dict:
        updated = dict(features)
        if "edge_index" not in updated:
            return updated
        signed = segment_values(series, step, np.asarray(updated["edge_index"], dtype=int))
        updated[FLOW_PLAYBACK_SIGNED_COLUMN] = signed
        updated[FLOW_PLAYBACK_COLUMN] = np.abs(signed)
        with np.errstate(divide="ignore", invalid="ignore"):
            updated[FLOW_PLAYBACK_LOG_COLUMN] = np.where(
                np.abs(signed) > 0, np.log10(np.abs(signed)), np.nan
            )
        return updated

    layer.features = with_step(
        {name: layer.features[name].to_numpy() for name in layer.features.columns}
    )
    tag = getattr(layer, "metadata", {}).get(OURS) or {}
    cache = tag.get("z_filter_full")
    if isinstance(cache, dict) and isinstance(cache.get("features"), Mapping):
        tag = dict(tag)
        tag["z_filter_full"] = {**cache, "features": with_step(cache["features"])}
        metadata = dict(getattr(layer, "metadata", {}) or {})
        metadata[OURS] = tag
        layer.metadata = metadata
    column = FLOW_PLAYBACK_LOG_COLUMN if log else FLOW_PLAYBACK_COLUMN
    _colour_layer(layer, column, "continuous", (), limits)
    if simulated_only:
        _hide_unsimulated(layer, column)


def _hide_unsimulated(layer, column: str) -> None:
    """Make the vessels the series has no flow for fully transparent, so
    only the simulated network shows. The tubes follow the vessels' colours,
    alpha included."""
    import numpy as np

    values = np.asarray(layer.features[column], dtype=float)
    missing = ~np.isfinite(values)
    if not missing.any():
        return
    try:
        rgba = np.array(layer.edge_color, dtype=float, copy=True)
    except (AttributeError, TypeError, ValueError):
        return
    if rgba.ndim != 2 or rgba.shape[0] != values.size or rgba.shape[1] != 4:
        return
    rgba[missing, 3] = 0.0
    layer.edge_color = rgba


#: Play runs the whole series in about this many seconds by default.
DEFAULT_PLAY_SECONDS = 30.0
#: Below this share of the results' branches on screen, the network shown is
#: taken for a different one and the panel says so.
MATCH_WARNING_SHARE = 0.5


def playback_match(layer, series) -> tuple[int, int]:
    """How many of *series*' branches the vessels *layer* draws, of how many."""
    import numpy as np

    drawn = np.unique(np.asarray(layer.features["edge_index"], dtype=int))
    return int(np.isin(series.branch_ids, drawn).sum()), int(series.branch_ids.size)


def _scale_bar(layer, limits, log: bool, unit: str):
    """A horizontal colour bar of the layer's colour map over *limits*, with
    its ends and middle labelled in flow units (back from log10 with *log*)."""
    import numpy as np
    from qtpy.QtGui import QColor, QImage, QPixmap

    colormap = getattr(layer, "edge_colormap", None)
    width, height = 256, 14
    image = QImage(width, height, QImage.Format.Format_RGB32)
    try:
        colours = np.asarray(colormap.map(np.linspace(0.0, 1.0, width)))
    except Exception:  # noqa: BLE001 - no map yet: a grey bar
        colours = np.tile([0.5, 0.5, 0.5, 1.0], (width, 1))
    for x in range(width):
        r, g, b = (int(255 * float(c)) for c in colours[x][:3])
        colour = QColor(r, g, b).rgb()
        for y in range(height):
            image.setPixel(x, y, colour)
    pixmap = QPixmap.fromImage(image)
    if limits is None:
        return pixmap, ("", "", "")
    low, high = limits
    ticks = (low, (low + high) / 2, high)
    if log:
        ticks = tuple(10.0 ** t for t in ticks)
    return pixmap, tuple(f"{t:.3g} {unit}".strip() for t in ticks)


def _canvas_overlay(viewer):
    """A translucent box pinned to the bottom right of the viewer's canvas,
    kept there when the canvas resizes; it replaces the one a previous
    playback left. None when the viewer has no Qt canvas."""
    from qtpy.QtCore import QEvent, QObject
    from qtpy.QtWidgets import QFrame, QVBoxLayout

    try:
        canvas = viewer.window._qt_viewer.canvas.native
    except Exception:  # noqa: BLE001 - a viewer without a window
        return None
    host = canvas.parentWidget() or canvas
    old = getattr(viewer, "_haemolynx_flow_overlay", None)
    if old is not None:
        try:
            old.deleteLater()
        except RuntimeError:  # already gone with its window
            pass
    box = QFrame(host)
    box.setObjectName("haemolynx_flow_overlay")
    box.setStyleSheet(
        "#haemolynx_flow_overlay { background: rgba(20, 20, 20, 190); border-radius: 6px; }"
        " QLabel { color: white; background: transparent; }"
    )
    QVBoxLayout(box).setContentsMargins(10, 8, 10, 8)
    margin = 12

    def place() -> None:
        box.adjustSize()
        corner = canvas.geometry().bottomRight() if host is not canvas else canvas.rect().bottomRight()
        box.move(corner.x() - box.width() - margin, corner.y() - box.height() - margin)
        box.raise_()

    class _Follow(QObject):
        def eventFilter(self, _obj, event):  # noqa: N802 - Qt's name
            if event.type() in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show):
                place()
            return False

    follower = _Follow(box)
    canvas.installEventFilter(follower)
    box.place = place
    box._follower = follower
    viewer._haemolynx_flow_overlay = box
    return box


def open_flow_playback(viewer, series, status_label=None, *, autoplay: bool = True):
    """A dock over *series* that colours the vessels layer by flow: Play /
    Pause (playing on its own with *autoplay*), a speed in simulated seconds
    per second, a draggable time bar, Log colour and a colour scale bar.
    Returns the dock's widget (with ``slider``, ``play_button``,
    ``time_label``, ``timer``, ``speed``, ``log_check``, ``scale_labels``
    and ``match_label`` on it), or None without a vessels layer."""
    import numpy as np
    from qtpy.QtCore import Qt, QTimer
    from qtpy.QtWidgets import (
        QCheckBox,
        QDoubleSpinBox,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QSlider,
        QVBoxLayout,
        QWidget,
    )

    from haemolynx.gui.results import VESSELS

    layer = viewer.layers[VESSELS] if VESSELS in viewer.layers else None
    if layer is None or "edge_index" not in getattr(layer, "features", {}):
        if status_label is not None:
            status_label.setText("Show a run's vessels first: there is no vessels layer to colour.")
        return None
    times = np.asarray(series.times, dtype=float)
    duration = float(times[-1] - times[0]) if times.size > 1 else 0.0
    # A CA results column names its unit (flow_um3_per_s): show it plainly.
    column_name = series.flow_column.lower()
    unit = (
        "µm³/s" if "um3" in column_name else "m³/s" if "m3" in column_name
        else series.flow_column
    )

    panel = QWidget()
    panel.setObjectName("haemolynx_flow_playback")
    panel.setMinimumHeight(170)
    column = QVBoxLayout(panel)

    found, total = playback_match(layer, series)
    match_label = QLabel("")
    match_label.setWordWrap(True)
    if found == 0 or found < MATCH_WARNING_SHARE * total:
        match_label.setText(
            f"⚠ Only {found} of the {total} simulated branches are on screen: this is not "
            "the network the vessel array was exported from. Load that run (Load run) "
            "and play again."
        )
        match_label.setStyleSheet("color: #ff6b6b; font-weight: bold;")
    else:
        match_label.setText(f"{found} of {total} simulated branches on screen.")
    column.addWidget(match_label)

    time_label = QLabel("")
    time_label.setStyleSheet("font-size: 14px; font-weight: bold;")

    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setObjectName("haemolynx_flow_time_bar")
    slider.setRange(0, max(series.steps - 1, 0))
    slider.setMinimumHeight(24)
    slider.setTracking(True)
    slider.setToolTip(TOOLTIPS["slider"])
    column.addWidget(slider)

    play_button = QPushButton("Play")
    play_button.setToolTip(TOOLTIPS["play_button"])
    speed = QDoubleSpinBox()
    speed.setObjectName("haemolynx_flow_speed")
    speed.setDecimals(2)
    speed.setRange(0.01, max(duration, 1.0) * 10)
    speed.setValue(max(duration / DEFAULT_PLAY_SECONDS, 0.01) if duration else 1.0)
    speed.setPrefix("Speed: ")
    speed.setSuffix(" sim s per s")
    speed.setToolTip(TOOLTIPS["speed"])
    log_check = QCheckBox("Log colour")
    log_check.setChecked(True)
    log_check.setToolTip(TOOLTIPS["log"])
    simulated_check = QCheckBox("Simulated vessels only")
    simulated_check.setChecked(True)
    simulated_check.setToolTip(TOOLTIPS["simulated_only"])
    controls = QHBoxLayout()
    controls.addWidget(play_button)
    controls.addWidget(speed)
    controls.addWidget(log_check)
    controls.addWidget(simulated_check)
    controls.addStretch(1)
    column.addLayout(controls)

    scale_title = QLabel("")
    bar = QLabel()
    bar.setObjectName("haemolynx_flow_scale_bar")
    bar.setScaledContents(True)
    bar.setFixedHeight(14)
    bar.setMinimumWidth(256)
    scale_labels = [QLabel(""), QLabel(""), QLabel("")]
    ticks = QHBoxLayout()
    ticks.addWidget(scale_labels[0])
    ticks.addStretch(1)
    ticks.addWidget(scale_labels[1])
    ticks.addStretch(1)
    ticks.addWidget(scale_labels[2])
    # The time and the colour bar sit on the canvas's bottom right; in the
    # dock only when there is no canvas to put them on.
    overlay = _canvas_overlay(viewer)
    target = overlay.layout() if overlay is not None else column
    target.addWidget(time_label)
    target.addWidget(scale_title)
    target.addWidget(bar)
    target.addLayout(ticks)

    timer = QTimer(panel)
    timer.setInterval(50)
    limits = series.abs_limits(log=True)
    clock = {"t": float(times[0]) if times.size else 0.0}

    def redraw_scale() -> None:
        log = log_check.isChecked()
        scale_title.setText(
            f"{'log10 ' if log else ''}|flow| ({unit}); the run's extreme 0.5% saturate"
        )
        pixmap, texts = _scale_bar(layer, limits, log, "")
        bar.setPixmap(pixmap)
        for label, text in zip(scale_labels, texts):
            label.setText(text)
        if overlay is not None:
            overlay.place()

    def show(step: int) -> None:
        apply_flow_playback_step(
            layer, series, step, limits, log=log_check.isChecked(),
            simulated_only=simulated_check.isChecked(),
        )
        time_label.setText(
            f"t = {series.times[step]:.6g} s of {times[-1]:.6g} s  ({step + 1} of {series.steps})"
        )

    def on_slider(step: int) -> None:
        clock["t"] = float(times[step])
        show(step)

    def relimit() -> None:
        nonlocal limits
        limits = series.abs_limits(log=log_check.isChecked())
        show(slider.value())
        redraw_scale()

    def advance() -> None:
        if not times.size:
            return
        clock["t"] += speed.value() * timer.interval() / 1000.0
        if clock["t"] > times[-1]:
            clock["t"] = float(times[0])
        step = int(np.clip(np.searchsorted(times, clock["t"], side="right") - 1, 0, times.size - 1))
        if step != slider.value():
            slider.blockSignals(True)
            slider.setValue(step)
            slider.blockSignals(False)
            show(step)

    def toggle() -> None:
        if timer.isActive():
            timer.stop()
            play_button.setText("Play")
        else:
            timer.start()
            play_button.setText("Pause")

    slider.valueChanged.connect(on_slider)
    timer.timeout.connect(advance)
    play_button.clicked.connect(toggle)
    log_check.toggled.connect(lambda _checked: relimit())
    simulated_check.toggled.connect(lambda _checked: show(slider.value()))
    panel.slider, panel.play_button, panel.time_label, panel.timer = (
        slider, play_button, time_label, timer,
    )
    panel.log_check, panel.speed, panel.scale_labels, panel.match_label = (
        log_check, speed, scale_labels, match_label,
    )
    panel.simulated_check = simulated_check
    panel.match = (found, total)
    panel.overlay = overlay
    if series.steps:
        show(0)
    redraw_scale()
    if overlay is not None:
        overlay.show()
        overlay.place()
    _dock(viewer, panel, "CA flow over time", "bottom")
    if autoplay and series.steps > 1:
        toggle()
    return panel


def _dock(viewer, widget, name: str, area: str) -> None:
    try:
        viewer.window.add_dock_widget(widget, name=name, area=area)
    except Exception:  # noqa: BLE001 - a viewer without a window still gets the widget
        logger.debug("could not dock %s", name, exc_info=True)


def add_ca_dock(viewer) -> Any:
    """:func:`ca_export_controls` in a dock of its own (from napari's console)."""
    panel = ca_export_controls(viewer)
    _dock(viewer, panel, "Circulatory Autogen", "right")
    return panel


def ca_export_controls(
    viewer, connectivity_csv: Callable[[Path], Path | None] | None = None
) -> Any:
    """The Circulatory Autogen controls: module ticks, pericytes, the radius
    step, Export CA vessel array... and Play CA flow results.... Returns
    their widget, carrying its controls and ``export_vessel_array(source,
    target)`` / ``play_flow_results(results, vessel_array=None)``.

    With *connectivity_csv* (writes the network on screen's connectivity CSV
    to the path it is given; None when there is nothing to export), Export
    converts the network on screen: its connectivity CSV is written beside
    the vessel array as ``<name>_connectivity.csv``. Without it, Export asks
    for a connectivity CSV."""
    from qtpy.QtWidgets import (
        QCheckBox,
        QDoubleSpinBox,
        QFileDialog,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    from haemolynx.graph.ca_vessel_array import RADIUS_STEP_UM

    panel = QWidget()
    panel.setObjectName("haemolynx_ca_tools")
    layout = QVBoxLayout(panel)
    ticks_row = QHBoxLayout()
    ticks = {}
    for key, label in (
        ("capillary", "Capillary"),
        ("hematocrit", "Hematocrit"),
        ("directionality", "Directionality"),
        ("um_scaled", "µm scaled"),
    ):
        tick = QCheckBox(label)
        tick.setChecked(True)
        tick.setObjectName(f"haemolynx_ca_{key}")
        tick.setToolTip(TOOLTIPS["modules"])
        ticks[key] = tick
        ticks_row.addWidget(tick)
    pericyte_check = QCheckBox("Include pericytes (capillaries)")
    pericyte_check.setObjectName("haemolynx_ca_pericytes")
    pericyte_check.setToolTip(TOOLTIPS["pericytes"])
    step_box = QDoubleSpinBox()
    step_box.setObjectName("haemolynx_ca_radius_step")
    step_box.setDecimals(3)
    step_box.setRange(0.0, 100.0)
    step_box.setSingleStep(0.05)
    step_box.setValue(RADIUS_STEP_UM)
    step_box.setSuffix(" µm")
    step_box.setToolTip(TOOLTIPS["radius_step"])
    step_label = QLabel("Radius step")
    step_label.setToolTip(TOOLTIPS["radius_step"])
    export_button = QPushButton("Export CA vessel array...")
    export_button.setObjectName("haemolynx_ca_vessel_array_export")
    export_button.setToolTip(TOOLTIPS["export"])
    play_button = QPushButton("Play CA flow results...")
    play_button.setObjectName("haemolynx_ca_flow_playback")
    play_button.setToolTip(TOOLTIPS["play"])
    status = QLabel("")
    status.setObjectName("haemolynx_ca_status")
    status.setWordWrap(True)

    layout.addLayout(ticks_row)
    options = QHBoxLayout()
    options.addWidget(pericyte_check)
    options.addWidget(step_label)
    options.addWidget(step_box)
    layout.addLayout(options)
    buttons = QHBoxLayout()
    buttons.addWidget(export_button)
    buttons.addWidget(play_button)
    layout.addLayout(buttons)
    layout.addWidget(status)

    def export_vessel_array(source, target) -> Path | None:
        """Convert connectivity CSV *source* to a CA vessel array at *target*
        with the dock's choices. Nothing is written when a junction cannot
        be wired; the status says which."""
        from haemolynx.graph.ca_vessel_array import (
            ca_vessel_array_from_connectivity_csv,
            module_set,
            write_ca_vessel_array,
        )

        try:
            modules = module_set(**{k: t.isChecked() for k, t in ticks.items()})
            converted = ca_vessel_array_from_connectivity_csv(
                source, modules=modules, pericytes=pericyte_check.isChecked(),
                radius_step_um=float(step_box.value()),
            )
        except Exception as error:  # noqa: BLE001 - a bad file must not crash the dock
            status.setText(f"Could not convert {source}: {error}")
            return None
        if converted.problems:
            status.setText(f"Not written. {converted.summary()}")
            return None
        written = write_ca_vessel_array(target, converted)
        logger.info("Exported a CA vessel array to %s: %s", written, converted.summary())
        status.setText(f"Wrote {written}: {converted.summary()}")
        return written

    def export_network_on_screen(target) -> Path | None:
        """The network on screen as a CA vessel array at *target*, its
        connectivity CSV written beside it first."""
        target = Path(target)
        stem = target.stem.removesuffix("_vessel_array")
        source = connectivity_csv(target.with_name(f"{stem}_connectivity.csv"))
        if source is None:
            status.setText("Nothing to export yet: no network on screen.")
            return None
        return export_vessel_array(source, target)

    def play_flow_results(results_csv, vessel_array_csv=None):
        """Read a long CSV of simulated flow over time and open the time
        slider over the vessels layer. Returns the playback panel, or None."""
        from haemolynx.gui.flow_playback import read_flow_timeseries

        try:
            series = read_flow_timeseries(results_csv, vessel_array_csv)
        except Exception as error:  # noqa: BLE001 - a bad file must not crash the dock
            status.setText(f"Could not read {results_csv}: {error}")
            return None
        if series.steps == 0 or series.branch_ids.size == 0:
            status.setText(f"No flows to show in {results_csv}.")
            return None
        playback = open_flow_playback(viewer, series, status)
        if playback is not None:
            found, total = playback.match
            status.setText(
                f"Playing {Path(results_csv).name}: {series.steps} time points; "
                f"{found} of {total} simulated branches on screen"
                + ("." if found >= MATCH_WARNING_SHARE * total
                   else ": not the network that was simulated, load its run.")
            )
        return playback

    def on_export() -> None:
        if connectivity_csv is not None:
            target, _filter = QFileDialog.getSaveFileName(
                panel, "Save CA vessel array", "", "CSV (*.csv)"
            )
            if target:
                export_network_on_screen(target)
            return
        source, _filter = QFileDialog.getOpenFileName(
            panel, "Connectivity CSV to convert", "", "CSV (*.csv)"
        )
        if not source:
            return
        suggested = Path(source).with_name(
            Path(source).stem.removesuffix("_connectivity") + "_vessel_array.csv"
        )
        target, _filter = QFileDialog.getSaveFileName(
            panel, "Save CA vessel array", str(suggested), "CSV (*.csv)"
        )
        if target:
            export_vessel_array(source, target)

    def on_play() -> None:
        import pandas as pd

        from haemolynx.gui.flow_playback import ID_COLUMNS, _norm

        results, _filter = QFileDialog.getOpenFileName(
            panel, "CA flow results (one row per time and vessel)", "", "CSV (*.csv)"
        )
        if not results:
            return
        header = [_norm(c) for c in pd.read_csv(results, nrows=0).columns]
        vessel_array = None
        if not any(_norm(c) in header for c in ID_COLUMNS):
            vessel_array, _filter = QFileDialog.getOpenFileName(
                panel, "The CA vessel array the run used", str(Path(results).parent),
                "CSV (*.csv)",
            )
            if not vessel_array:
                return
        play_flow_results(results, vessel_array)

    export_button.clicked.connect(on_export)
    play_button.clicked.connect(on_play)
    panel.ticks, panel.pericyte_check, panel.radius_step = ticks, pericyte_check, step_box
    panel.export_button, panel.play_button, panel.status = export_button, play_button, status
    panel.export_vessel_array, panel.play_flow_results = export_vessel_array, play_flow_results
    panel.export_network_on_screen = export_network_on_screen
    return panel

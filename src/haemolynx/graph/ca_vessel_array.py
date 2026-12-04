"""Connectivity CSV -> Circulatory Autogen (CA) bond-graph vessel array.

Reads the table the post-processing tab's "Export connectivity CSV" writes
(:data:`haemolynx.graph.connectivity.CONNECTIVITY_COLUMNS`) and writes a CA
``*_vessel_array.csv``: ``name, BC_type, vessel_type, inp_vessels,
out_vessels`` plus columns that tie every CA module back to the HaemoLynx
network, so a simulation's results can be loaded onto it again.

Bond-graph rules
----------------
Modules joined end to end must alternate P (pressure) and V (flow) ports, so
P-P and V-V joins are not allowed. Every vessel is a PP module and every
junction a VV module (``vv_junction``): vessel -> junction -> vessel.

* A node with one vessel in and one out is no junction. Its two vessels are
  merged into one CA vessel (P-P cannot join), lengths summed and the
  diameter the one of equal Poiseuille resistance,
  ``(L / sum(L_i / D_i**4)) ** 0.25``. The ``branch_ids`` column lists every
  branch merged, joined by ``+``. Where the radius steps by
  :data:`RADIUS_STEP_UM` or more they stay apart instead, joined PP-VP: the
  chain's first vessel a PP module, each after it a VP (``vp``, and
  ``vp_H1``/``vp_H2`` into the junction downstream). An outlet module has no
  VP form, so an outlet chain is merged whatever its steps.
* A junction takes up to two vessels in (its ports 1, 2) and two out (ports
  3, 4), in that order in its ``inp_vessels`` / ``out_vessels``. A vessel's
  ``BC_type`` names the ports it uses: ``pp_H3L_H1R`` leaves its upstream
  junction by port 3 and enters its downstream junction by port 1;
  ``pp_H1`` is an inlet vessel entering port 1, ``pp_H3`` an outlet vessel
  leaving port 3.
* With pericytes, every capillary (branch order B..., or Unknown_Cap) that
  leaves a junction (the daughter, the one on the right when the network
  runs left to right from its inlets) is the pericyte module, with the same
  port names. Inlet and outlet vessels, arterioles and venules get none.

The connectivity CSV orients each vessel away from the inlets by path
length, not by solved flow. Where that leaves a node no bond-graph junction
can take (nothing leaving it, nothing entering, or three either way) a
vessel is turned round when that mends the node without breaking the other
end; what cannot be mended is reported, not written.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "CA_EXTRA_COLUMNS",
    "CA_VESSEL_ARRAY_COLUMNS",
    "CaModuleSet",
    "CaVesselArray",
    "MODULE_SETS",
    "RADIUS_STEP_UM",
    "VESSEL_ARRAY_COLUMNS",
    "ca_vessel_array_from_connectivity_csv",
    "ca_vessel_array_rows",
    "main",
    "module_set",
    "read_vessel_array_map",
    "write_ca_vessel_array",
]

#: CA's own vessel-array columns.
CA_VESSEL_ARRAY_COLUMNS = ("name", "BC_type", "vessel_type", "inp_vessels", "out_vessels")
#: Extra columns tying each module back to the HaemoLynx network. CA reads
#: them and ignores them; their cells hold no spaces (CA keeps only a cell's
#: first word outside the name and vessel columns).
CA_EXTRA_COLUMNS = (
    "branch_ids",
    "node_id",
    "from_node",
    "to_node",
    "length_um",
    "diameter_um",
    "branch_order",
    "haemolynx_note",
)
#: The vessel array's whole header, as :func:`write_ca_vessel_array` writes it.
VESSEL_ARRAY_COLUMNS = CA_VESSEL_ARRAY_COLUMNS + CA_EXTRA_COLUMNS


@dataclass(frozen=True)
class CaModuleSet:
    """The CA ``vessel_type`` of each kind of module, for one choice of the
    capillary / hematocrit / directionality / micrometre-scaled ticks."""

    vessel: str
    junction: str
    pericyte: str | None
    inlet: str
    outlet: str


#: ``(capillary, hematocrit, directionality, um_scaled)`` -> module set, for
#: the combinations CA's BG_modules_config.json has modules for.
MODULE_SETS: dict[tuple[bool, bool, bool, bool], CaModuleSet] = {
    (True, True, True, True): CaModuleSet(
        vessel="capillary_H_D_um_scaled",
        junction="capillary_H_D_um_scaled_leak_proof",
        pericyte="capillary_H_D_pericyte_stall_Neut_um",
        inlet="capillary_H_D_um_scaled_4phase_inlet",
        outlet="capillary_H_D_um_scaled_4phase_outlet",
    ),
    (True, True, True, False): CaModuleSet(
        vessel="capillary_H_D",
        junction="capillary_H_D",
        pericyte="capillary_H_D_pericyte",
        inlet="capillary_H_D",
        outlet="capillary_H_D",
    ),
}


def module_set(
    capillary: bool = True,
    hematocrit: bool = True,
    directionality: bool = True,
    um_scaled: bool = True,
) -> CaModuleSet:
    """The module set for these ticks. Raises ValueError for a combination
    CA has no bond-graph capillary modules for."""
    key = (bool(capillary), bool(hematocrit), bool(directionality), bool(um_scaled))
    try:
        return MODULE_SETS[key]
    except KeyError:
        names = ("capillary", "hematocrit", "directionality", "micrometre-scaled")
        chosen = ", ".join(n for n, on in zip(names, key) if on) or "none"
        raise ValueError(
            f"CA has no bond-graph modules for this choice ({chosen}); "
            "capillary, hematocrit and directionality must be ticked."
        ) from None


@dataclass
class CaVesselArray:
    """A converted network: rows to write, and what the conversion did."""

    rows: list[dict[str, str]]
    merged: list[list[int]] = field(default_factory=list)
    left_out: dict[int, str] = field(default_factory=dict)
    reversed_branches: list[int] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    pericytes: int = 0
    outlet_pericytes_skipped: list[int] = field(default_factory=list)
    steps_merged_at_outlets: list[int] = field(default_factory=list)

    @property
    def vessels(self) -> int:
        return sum(1 for r in self.rows if r["BC_type"][:2] in ("pp", "vp"))

    @property
    def radius_steps(self) -> int:
        return sum(1 for r in self.rows if r["BC_type"].startswith("vp"))

    @property
    def junctions(self) -> int:
        return sum(1 for r in self.rows if r["BC_type"].startswith("vv"))

    def summary(self) -> str:
        parts = [f"{self.vessels} vessels, {self.junctions} junctions"]
        if self.pericytes:
            parts.append(f"{self.pericytes} with a pericyte")
        chained = [m for m in self.merged if len(m) > 1]
        if chained:
            parts.append(f"{len(chained)} chains merged")
        if self.radius_steps:
            parts.append(f"{self.radius_steps} radius steps kept as PP-VP joins")
        if self.steps_merged_at_outlets:
            parts.append(
                f"{len(self.steps_merged_at_outlets)} outlet chains merged across a radius step "
                "(no VP outlet module)"
            )
        if self.left_out:
            parts.append(f"{len(self.left_out)} branches left out (no inlet-to-outlet path)")
        stubs = sum(1 for r in self.rows if "let_stub:" in r.get("haemolynx_note", ""))
        if stubs:
            parts.append(f"{stubs} boundary stubs added at inlet/outlet junctions")
        if self.reversed_branches:
            parts.append(f"{len(self.reversed_branches)} branches turned round")
        if self.outlet_pericytes_skipped:
            parts.append(
                f"{len(self.outlet_pericytes_skipped)} outlet vessels kept without a pericyte"
            )
        text = "; ".join(parts) + "."
        if self.problems:
            text += " Problems: " + " ".join(self.problems)
        return text


# --- reading the connectivity CSV ------------------------------------------------


@dataclass
class _Branch:
    bid: int
    start: str  # node ID, or a virtual tip "in:<bid>" / "out:<bid>"
    end: str
    length: float
    diameter: float
    order: str
    notes: str
    inlet: bool
    outlet: bool


def _float(text: Any) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return float("nan")
    return value


def _cell(row: Mapping[str, str], *names: str) -> str:
    for name in names:
        if name in row and row[name] is not None:
            return str(row[name]).strip()
    return ""


def _read_branches(rows: Iterable[Mapping[str, str]]) -> list[_Branch]:
    branches = []
    for row in rows:
        bid_text = _cell(row, "Branch ID", "branch ID")
        if not bid_text:
            continue
        bid = int(float(bid_text))
        notes = _cell(row, "Notes", "note")
        lowered = notes.lower()
        start = _cell(row, "From node ID", "from node")
        end = _cell(row, "To node ID", "to node")
        parts = [part.strip() for part in lowered.split(";")]
        inlet = "inlet" in parts
        outlet = "outlet" in parts
        branches.append(
            _Branch(
                bid=bid,
                start=start or f"in:{bid}",
                end=end or f"out:{bid}",
                length=_float(_cell(row, "Length (um)", "length (um)")),
                diameter=_float(_cell(row, "Diameter (um)", "diameter (um)")),
                order=_cell(row, "Branch order", "branch order"),
                notes=notes,
                inlet=inlet or not start,
                outlet=outlet or not end,
            )
        )
    return branches


#: A boundary stub's length (um): the open end CA needs where an inlet or
#: outlet node is a junction of the network's own vessels.
BOUNDARY_STUB_LENGTH_UM = 1.0


def _boundary_tips(branches: list[_Branch]) -> list[_Branch]:
    """Make every inlet and outlet an open end CA can put a boundary module on.

    A boundary node only one branch touches is that branch's open tip (an
    older CSV names it). Where two or more branches meet at one, a short stub
    (:data:`BOUNDARY_STUB_LENGTH_UM`, the widest of their diameters, negative
    branch ID, no HaemoLynx branch) carries the boundary, and the branches
    there become ordinary vessels."""
    degree: dict[str, int] = {}
    for b in branches:
        for node in {b.start, b.end}:
            degree[node] = degree.get(node, 0) + 1
    inlet_nodes = {b.start for b in branches if b.inlet and not _is_tip(b.start)}
    outlet_nodes = {b.end for b in branches if b.outlet and not _is_tip(b.end)}
    for b in branches:
        if b.inlet and b.start in inlet_nodes and degree[b.start] == 1:
            b.start = f"in:{b.bid}"
        if b.outlet and b.end in outlet_nodes and degree[b.end] == 1:
            b.end = f"out:{b.bid}"
    stubs: list[_Branch] = []
    for kind, nodes in (("in", inlet_nodes), ("out", outlet_nodes)):
        for node in sorted(n for n in nodes if degree[n] > 1):
            widest = max(
                (b.diameter for b in branches if node in (b.start, b.end) and b.diameter > 0),
                default=float("nan"),
            )
            for b in branches:
                if kind == "in" and b.start == node:
                    b.inlet = False
                if kind == "out" and b.end == node:
                    b.outlet = False
            bid = -(len(stubs) + 1)
            stubs.append(_Branch(
                bid=bid,
                start=f"in:{bid}" if kind == "in" else node,
                end=node if kind == "in" else f"out:{bid}",
                length=BOUNDARY_STUB_LENGTH_UM,
                diameter=widest,
                order="",
                notes=f"{kind}let_stub:{node}",
                inlet=kind == "in",
                outlet=kind == "out",
            ))
    # Left to right: inlet stubs first, outlet stubs last.
    return [b for b in stubs if b.inlet] + branches + [b for b in stubs if b.outlet]


def _is_tip(node: str) -> bool:
    return node.startswith(("in:", "out:"))


# --- the conversion --------------------------------------------------------------


def _prune_to_inlet_outlet(branches: list[_Branch], left_out: dict[int, str]) -> list[_Branch]:
    """Keep the branches some inlet-to-outlet path runs along, by the rule
    :func:`haemolynx.graph.connectivity.inlet_to_outlet_vessels` uses: with
    every inlet joined to a virtual source, every outlet to a virtual sink
    and the source to the sink, a branch is kept when it shares a
    biconnected component with that source-sink edge. Self-loops, dead ends
    and loops hanging off one node are left out."""
    import networkx as nx

    kept = []
    for b in branches:
        if b.start == b.end:
            left_out[b.bid] = "self-loop"
        else:
            kept.append(b)
    source, sink = "__source__", "__sink__"
    H = nx.Graph()
    for b in kept:
        H.add_edge(b.start, b.end)
        if b.inlet:
            H.add_edge(source, b.start)
        if b.outlet:
            H.add_edge(sink, b.end)
    if source not in H or sink not in H:
        for b in kept:
            left_out[b.bid] = "no inlet or no outlet"
        return []
    H.add_edge(source, sink)
    through: set[frozenset] = set()
    for component in nx.biconnected_component_edges(H):
        pairs = {frozenset(edge) for edge in component}
        if frozenset((source, sink)) in pairs:
            through = pairs
            break
    result = []
    for b in kept:
        if frozenset((b.start, b.end)) in through:
            result.append(b)
        else:
            left_out[b.bid] = "off every inlet-to-outlet path"
    return result


def _orient_by_potential(branches: list[_Branch], reversed_ids: list[int]) -> None:
    """Orient every branch from high to low pressure of a Poiseuille solve
    (conductance ``D**4 / L``, inlets at 1, outlets at 0). A solution of
    Laplace's equation has no interior maximum or minimum, so every node
    that is no inlet or outlet gets a branch in and a branch out. Ties keep
    the connectivity CSV's direction."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    fixed: dict[str, float] = {}
    for b in branches:
        if b.inlet:
            fixed[b.start] = 1.0
    for b in branches:
        if b.outlet:
            fixed.setdefault(b.end, 0.0)
    nodes = sorted({n for b in branches for n in (b.start, b.end)})
    free = [n for n in nodes if n not in fixed]
    if not free:
        return
    index = {n: i for i, n in enumerate(free)}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs = np.zeros(len(free))
    for b in branches:
        g = b.diameter**4 / b.length if b.length > 0 and b.diameter > 0 else 1.0
        for a, c in ((b.start, b.end), (b.end, b.start)):
            if a not in index:
                continue
            i = index[a]
            rows.append(i)
            cols.append(i)
            vals.append(g)
            if c in index:
                rows.append(i)
                cols.append(index[c])
                vals.append(-g)
            else:
                rhs[i] += g * fixed[c]
    A = coo_matrix((vals, (rows, cols)), shape=(len(free), len(free))).tocsr()
    x = np.atleast_1d(spsolve(A, rhs))
    potential = dict(fixed)
    potential.update({n: float(x[index[n]]) for n in free})
    for b in branches:
        if b.inlet or b.outlet:
            continue
        if potential[b.end] - potential[b.start] > 1e-12:
            b.start, b.end = b.end, b.start
            reversed_ids.append(b.bid)


def _mend_directions(branches: list[_Branch], reversed_ids: list[int]) -> None:
    """Turn branches round where that gives every internal node 1-2 vessels
    in and 1-2 out (a ``vv_junction``'s ports, or a chain)."""

    def counts() -> tuple[dict[str, int], dict[str, int]]:
        outs: dict[str, int] = {}
        ins: dict[str, int] = {}
        for b in branches:
            outs[b.start] = outs.get(b.start, 0) + 1
            ins[b.end] = ins.get(b.end, 0) + 1
        return ins, outs

    def bad(node: str, ins: Mapping[str, int], outs: Mapping[str, int]) -> int:
        if _is_tip(node):
            return 0
        i, o = ins.get(node, 0), outs.get(node, 0)
        return (i == 0) + (o == 0) + max(0, i - 2) + max(0, o - 2)

    for _ in range(4 * len(branches) + 4):
        ins, outs = counts()
        nodes = [n for n in set(ins) | set(outs) if bad(n, ins, outs)]
        if not nodes:
            return
        improved = False
        for node in sorted(nodes):
            for b in branches:
                if node not in (b.start, b.end) or b.inlet or b.outlet:
                    continue
                other = b.end if b.start == node else b.start
                before = bad(node, ins, outs) + bad(other, ins, outs)
                b.start, b.end = b.end, b.start
                ins2, outs2 = counts()
                after = bad(node, ins2, outs2) + bad(other, ins2, outs2)
                if after < before:
                    if b.bid in reversed_ids:
                        reversed_ids.remove(b.bid)
                    else:
                        reversed_ids.append(b.bid)
                    improved = True
                    break
                b.start, b.end = b.end, b.start
            if improved:
                break
        if not improved:
            return


def _equivalent_diameter(parts: Sequence[_Branch]) -> float:
    lengths = [p.length for p in parts]
    if any(not (l > 0) for l in lengths) or any(not (p.diameter > 0) for p in parts):
        good = [p.diameter for p in parts if p.diameter > 0]
        return sum(good) / len(good) if good else float("nan")
    total = sum(lengths)
    return (total / sum(p.length / p.diameter**4 for p in parts)) ** 0.25


#: Branches joined end to end (one in, one out at their node) whose radii
#: differ by this much (um) or more stay separate modules, joined PP-VP.
RADIUS_STEP_UM = 0.1

_CAPILLARY_ORDER = re.compile(r"B\d*|Unknown_Cap")


def _is_capillary(order: str) -> bool:
    """Whether a branch order labels a capillary: B, B01, B12 ... (the
    tiers' own capillary label) or a global mask's Unknown_Cap."""
    return bool(_CAPILLARY_ORDER.fullmatch(str(order or "").strip()))


def _split_at_radius_steps(chain: list[_Branch], step_um: float) -> list[list[_Branch]]:
    """*chain* cut wherever the radius changes by *step_um* or more from one
    branch to the next; an unknown diameter is no step."""
    segments = [[chain[0]]]
    for before, after in zip(chain, chain[1:]):
        jump = abs(after.diameter - before.diameter) / 2.0
        if jump == jump and jump >= step_um - 1e-12:  # NaN is no step
            segments.append([after])
        else:
            segments[-1].append(after)
    return segments


def _fmt(value: float) -> str:
    if value != value:  # NaN
        return ""
    return f"{value:.3f}".rstrip("0").rstrip(".")


def ca_vessel_array_rows(
    connectivity_rows: Iterable[Mapping[str, str]],
    *,
    modules: CaModuleSet | None = None,
    pericytes: bool = False,
    radius_step_um: float = RADIUS_STEP_UM,
) -> CaVesselArray:
    """Convert connectivity-CSV rows to CA vessel-array rows (see the module
    docstring for the rules). Row order follows the connectivity CSV (from
    the inlets outwards), vessels first, then junctions."""
    modules = modules or module_set()
    branches = _boundary_tips(_read_branches(connectivity_rows))
    result = CaVesselArray(rows=[])
    branches = _prune_to_inlet_outlet(branches, result.left_out)
    _orient_by_potential(branches, result.reversed_branches)
    _mend_directions(branches, result.reversed_branches)
    order = {b.bid: i for i, b in enumerate(branches)}

    ins: dict[str, list[_Branch]] = {}
    outs: dict[str, list[_Branch]] = {}
    for b in branches:
        outs.setdefault(b.start, []).append(b)
        ins.setdefault(b.end, []).append(b)

    def is_chain(node: str) -> bool:
        return not _is_tip(node) and len(ins.get(node, ())) == 1 and len(outs.get(node, ())) == 1

    # Merge chains: walk from every branch whose start is no chain node.
    chains: list[list[_Branch]] = []
    seen: set[int] = set()
    for b in branches:
        if b.bid in seen or is_chain(b.start):
            continue
        chain = [b]
        seen.add(b.bid)
        while is_chain(chain[-1].end):
            nxt = outs[chain[-1].end][0]
            if nxt.bid in seen:
                break
            chain.append(nxt)
            seen.add(nxt.bid)
        chains.append(chain)
    for b in branches:  # a closed ring of chain nodes, with no way in
        if b.bid not in seen:
            result.left_out[b.bid] = "closed ring"
    isolated = [c for c in chains if _is_tip(c[0].start) and _is_tip(c[-1].end)]
    for c in isolated:  # an inlet straight to an outlet: no network
        for p in c:
            result.left_out[p.bid] = "isolated vessel"
    chains = [c for c in chains if c not in isolated]
    result.merged = [[p.bid for p in c] for c in chains]

    chain_starting = {c[0].start: [] for c in chains}
    chain_ending = {c[-1].end: [] for c in chains}
    for c in chains:
        chain_starting[c[0].start].append(c)
        chain_ending[c[-1].end].append(c)
    for lst in (*chain_starting.values(), *chain_ending.values()):
        lst.sort(key=lambda c: order[c[0].bid])

    junctions = [
        n for n in dict.fromkeys(
            [c[-1].end for c in chains] + [c[0].start for c in chains]
        ) if not _is_tip(n)
    ]

    def chain_is_inlet(c: list[_Branch]) -> bool:
        return _is_tip(c[0].start) or (c[0].inlet and c[0].start not in chain_ending)

    def chain_is_outlet(c: list[_Branch]) -> bool:
        return _is_tip(c[-1].end) or (c[-1].outlet and c[-1].end not in chain_starting)

    def has_pericyte(c: list[_Branch]) -> bool:
        """A pericyte on the capillary leaving a junction: never an inlet or
        outlet vessel, never an arteriole or venule."""
        return (
            pericytes and modules.pericyte is not None
            and not chain_is_inlet(c) and not chain_is_outlet(c)
            and c[0].bid >= 0 and _is_capillary(c[0].order)
        )

    # A chain splits where the radius steps by radius_step_um or more: PP
    # first, then VP after VP (P-V alternates). An outlet module has no VP
    # form, so an outlet chain stays one vessel.
    segments: dict[int, list[list[_Branch]]] = {}
    for c in chains:
        segs = _split_at_radius_steps(c, radius_step_um)
        if len(segs) > 1 and chain_is_outlet(c):
            result.steps_merged_at_outlets.append(c[0].bid)
            segs = [c]
        segments[c[0].bid] = segs
    result.merged = [[p.bid for p in seg] for c in chains for seg in segments[c[0].bid]]

    names: dict[int, str] = {}

    def segment_name(c: list[_Branch], k: int) -> str:
        seg = segments[c[0].bid][k]
        bid = seg[0].bid
        if bid not in names:
            if k > 0:
                names[bid] = f"P_V{bid}"
            elif bid < 0:  # a boundary stub, named after its node
                inlet = chain_is_inlet(c)
                node = c[0].end if inlet else c[-1].start
                names[bid] = f"{'inlet' if inlet else 'outlet'}_N{node}"
            elif chain_is_inlet(c):
                names[bid] = f"inlet_V{bid}"
            elif chain_is_outlet(c):
                names[bid] = f"outlet_V{bid}"
            elif has_pericyte(c):
                names[bid] = f"PB_V{bid}"
            else:
                names[bid] = f"P_V{bid}"
        return names[bid]

    def first_name(c: list[_Branch]) -> str:
        return segment_name(c, 0)

    def last_name(c: list[_Branch]) -> str:
        return segment_name(c, len(segments[c[0].bid]) - 1)

    # Junction ports: inputs 1, 2; outputs 3, 4.
    enter_port: dict[int, int] = {}  # chain (by first bid) -> port it enters downstream
    leave_port: dict[int, int] = {}  # chain -> port it leaves upstream by
    junction_rows: list[dict[str, str]] = []

    for node in junctions:
        inputs = chain_ending.get(node, [])
        outputs = chain_starting.get(node, [])
        if not inputs or not outputs or len(inputs) > 2 or len(outputs) > 2:
            result.problems.append(
                f"Node {node} has {len(inputs)} vessel(s) in and {len(outputs)} out; "
                "a vv_junction takes 1-2 each: split it in Post processing."
            )
        for port, c in enumerate(inputs[:2], start=1):
            enter_port[c[0].bid] = port
        for port, c in enumerate(outputs[:2], start=3):
            leave_port[c[0].bid] = port
        junction_rows.append({
            "name": f"J{node}",
            "BC_type": "vv_junction",
            "vessel_type": modules.junction,
            "inp_vessels": " ".join(last_name(c) for c in inputs),
            "out_vessels": " ".join(first_name(c) for c in outputs),
            "branch_ids": "",
            "node_id": node,
            "from_node": "",
            "to_node": "",
            "length_um": "",
            "diameter_um": "",
            "branch_order": "",
            "haemolynx_note": "",
        })

    vessel_rows: list[dict[str, str]] = []
    for c in sorted(chains, key=lambda c: order[c[0].bid]):
        bid = c[0].bid
        left = leave_port.get(bid)
        right = enter_port.get(bid)
        inlet, outlet = chain_is_inlet(c), chain_is_outlet(c)
        segs = segments[bid]
        if not left and not right:
            result.problems.append(f"Branch {bid} has no free junction port.")
        pericyte = has_pericyte(c)
        if pericyte:
            result.pericytes += 1
        if outlet and pericytes and left and bid >= 0 and _is_capillary(c[0].order):
            result.outlet_pericytes_skipped.append(bid)
        for k, seg in enumerate(segs):
            first, last = k == 0, k == len(segs) - 1
            notes = [p.notes for p in seg if p.bid < 0]
            if first:
                # PP: its left port from the upstream junction; its right port
                # into the downstream one only when it is the whole chain.
                into = right if last else None
                if left and into:
                    bc = f"pp_H{left}L_H{into}R"
                elif left:
                    bc = f"pp_H{left}"
                elif into:
                    bc = f"pp_H{into}"
                else:
                    bc = "pp"
                if inlet:
                    vtype = modules.inlet
                elif outlet:
                    vtype = modules.outlet
                    if bid in result.outlet_pericytes_skipped:
                        notes.append("outlet:no_pericyte_module")
                elif pericyte:
                    vtype = modules.pericyte
                else:
                    vtype = modules.vessel
            else:
                bc = f"vp_H{right}" if last and right else "vp"
                vtype = modules.vessel
                notes.append("radius_step")
            if bid in result.steps_merged_at_outlets:
                notes.append("steps_merged:outlet")
            if any(p.bid in result.reversed_branches for p in seg):
                notes.append("turned_round")
            start, end = seg[0].start, seg[-1].end
            vessel_rows.append({
                "name": segment_name(c, k),
                "BC_type": bc,
                "vessel_type": vtype,
                "inp_vessels": (
                    segment_name(c, k - 1) if not first
                    else "" if _is_tip(start) else f"J{start}"
                ),
                "out_vessels": (
                    segment_name(c, k + 1) if not last
                    else "" if _is_tip(end) else f"J{end}"
                ),
                "branch_ids": "+".join(str(p.bid) for p in seg if p.bid >= 0),
                "node_id": "",
                "from_node": "" if _is_tip(start) else start,
                "to_node": "" if _is_tip(end) else end,
                "length_um": _fmt(sum(p.length for p in seg)),
                "diameter_um": _fmt(_equivalent_diameter(seg)),
                "branch_order": "+".join(dict.fromkeys(p.order for p in seg if p.order)),
                "haemolynx_note": ";".join(notes),
            })
    # Inlet/outlet vessels whose open end was a node: no junction row exists
    # there, so the reference to it is dropped.
    junction_names = {r["name"] for r in junction_rows}
    for r in vessel_rows:
        for col in ("inp_vessels", "out_vessels"):
            if r[col].startswith("J") and r[col] not in junction_names:
                r[col] = ""
    result.rows = vessel_rows + junction_rows
    return result


def ca_vessel_array_from_connectivity_csv(
    path: Path | str,
    *,
    modules: CaModuleSet | None = None,
    pericytes: bool = False,
    radius_step_um: float = RADIUS_STEP_UM,
) -> CaVesselArray:
    """:func:`ca_vessel_array_rows` on the connectivity CSV at *path*."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return ca_vessel_array_rows(
            csv.DictReader(handle), modules=modules, pericytes=pericytes,
            radius_step_um=radius_step_um,
        )


def write_ca_vessel_array(path: Path | str, converted: CaVesselArray) -> Path:
    """Write *converted*'s rows to *path* (CA columns first)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(VESSEL_ARRAY_COLUMNS)
        )
        writer.writeheader()
        writer.writerows(converted.rows)
    return target


def read_vessel_array_map(path: Path | str) -> dict[str, list[int]]:
    """CA module name -> the HaemoLynx branch IDs it stands for, from a vessel
    array this module wrote (its ``branch_ids`` column). Junctions map to
    no branch."""
    mapping: dict[str, list[int]] = {}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = (row.get("name") or "").strip()
            ids = (row.get("branch_ids") or "").strip()
            if name:
                mapping[name] = [int(x) for x in ids.split("+") if x.strip()]
    return mapping


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m haemolynx.graph.ca_vessel_array connectivity.csv out.csv``."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert a HaemoLynx connectivity CSV to a Circulatory Autogen vessel array."
    )
    parser.add_argument("connectivity_csv")
    parser.add_argument("vessel_array_csv")
    parser.add_argument("--pericytes", action="store_true",
                        help="a pericyte on every capillary leaving a junction")
    parser.add_argument("--radius-step-um", type=float, default=RADIUS_STEP_UM,
                        help="radius difference (um) kept as a PP-VP join (default %(default)s)")
    parser.add_argument("--not-um-scaled", action="store_true",
                        help="the modules in metres, not micrometres")
    args = parser.parse_args(argv)
    converted = ca_vessel_array_from_connectivity_csv(
        args.connectivity_csv,
        modules=module_set(um_scaled=not args.not_um_scaled),
        pericytes=args.pericytes,
        radius_step_um=args.radius_step_um,
    )
    if converted.problems:
        print(f"Not written. {converted.summary()}")
        return 1
    written = write_ca_vessel_array(args.vessel_array_csv, converted)
    print(f"Wrote {written}: {converted.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

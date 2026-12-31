"""Matched, generation-free molecular edits on GraphES attributed endpoints."""

from __future__ import annotations

import copy
import math
import networkx as nx
import numpy as np
import torch

from grapher.models.grapher import attributed_diversification as kernel
from grapher.models.grapher.matched_ablation import _require, _same_invariants, _seed
from grapher.properties.summary import SummaryConfig
from grapher.rewiring_mlp.attributed.data import GraphCategoryVocabulary, GraphletBasis
from grapher.rewiring_mlp.generic.basis import TopologyGraphletBasis


def options_for(base, arm):
    """Translate the declared plan to the native selector without changing training YAML."""
    cfg = kernel.resolve_options(copy.deepcopy(base))
    if arm["arm"] == "TR":
        return cfg
    b = int(arm["min_steps"])
    _require(0 <= b <= 4 and b == int(arm["max_steps"]), "Expected a fixed molecular budget")
    cfg["random_steps"] = dict(distribution="uniform_integer", min_steps=b, max_steps=b)
    if b == 0:
        return cfg
    for key in ("proposal_budget", "valid_candidate_budget"):
        cfg[key] = int(arm[key])
    cfg.update(
        enabled=True,
        strict_same_bond=True,
        preserve_connectivity=True,
        preserve_neighbor_atom_type_by_bond_type=True,
        verify_bond_valence_preservation=True,
        rdkit_candidate_filter=True,
        reject_revisited_states=True,
        normalization="initial",
    )
    cfg["guidance"] = {k: float(arm[k]) for k in kernel.DEFAULT_ATTRIBUTED_DIVERSIFICATION["guidance"]}
    _require(math.isclose(sum(cfg["guidance"].values()), 1.9, abs_tol=1e-7), "Weight sum must equal 1.9")
    absolute = float(arm["step_and_initial_absolute_allowance"])
    relative = float(arm["step_and_initial_relative_allowance"])
    tau = float(arm["temperature_start"])
    _require(
        arm["temperature_schedule"] == "constant" and tau == float(arm["temperature_end"]),
        "Use a constant selection temperature",
    )
    _require(
        (absolute, relative) == ((0.0, 0.0) if arm["arm"] == "no_worsening" else (0.02, 0.25)),
        "Unexpected structural tolerances",
    )
    cfg["soft_selection"].update(
        temperature_schedule="constant",
        temperature_start=tau,
        temperature_end=tau,
        score_normalization="std",
        max_target_worsening=absolute,
        max_relative_target_worsening=relative,
    )
    cfg["target_trust_region"].update(
        enabled=True, absolute_worsening=absolute, relative_worsening=relative
    )
    kernel.validate_options(cfg)
    return cfg


def metadata(checkpoint):
    """Read frozen descriptor definitions only. No network is instantiated."""
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch 1.x
        state = torch.load(checkpoint, map_location="cpu")
    top, attr = state["topology_summary"], state["attribute_summary"]
    return dict(
        vocabulary=GraphCategoryVocabulary.from_dict(state["vocabulary"]),
        topology_basis=TopologyGraphletBasis.from_dict(top["graphlet_basis"]),
        typed_basis=GraphletBasis.from_dict(attr["graphlet_basis"]),
        topology_summary_config=SummaryConfig.from_dict(top["summary_config"]),
        typed_summary_config=SummaryConfig.from_dict(attr["summary_config"]),
    )


def replay_one(source, *, config, seed, index, **kwargs):
    """Use the same per-ID random stream in all fixed arms, even after earlier stops."""
    b = config["random_steps"]["max_steps"]
    _require(b == config["random_steps"]["min_steps"], "Expected fixed min and max steps")
    local_seed = _seed(seed, index, 620001)
    graph, row = kernel.diversify_same_bond_graph(
        source, config=config, rng=np.random.default_rng(local_seed), **kwargs
    )
    _same_invariants(source, graph, connectivity=True, label=f"{seed}:{index}")
    _require(
        not graph.is_multigraph() and not graph.is_directed() and not nx.number_of_selfloops(graph),
        "Non-simple graph after swap",
    )
    requested = row["requested_steps"]
    skipped = row["stop_reason"] == "disconnected_source_skipped"
    _require(requested == (0 if skipped else b), "Unexpected recorded request")
    trace = row.get("trace", [])
    _require(0 <= row["accepted_steps"] == len(trace) <= requested, "Incomplete molecular trajectory")
    if (
        config["soft_selection"]["max_target_worsening"] == 0
        and config["soft_selection"]["max_relative_target_worsening"] == 0
    ):
        for event in trace:
            _require(
                event["energy_after"] <= min(event["energy_before"], row["initial_energy"]) + 1.0e-12,
                "Energy increased in non-worsening control",
            )
    sid = f"{seed}:{index}"
    row.update(sample_id=sid, graph_index=index, planned_budget=b, rewiring_seed=local_seed)
    graph.graph["sample_id"] = sid
    graph.graph["attributed_diversification"] = dict(
        mode=config["mode"], planned_budget=b, requested_steps=requested, accepted_steps=len(trace)
    )
    return graph, row

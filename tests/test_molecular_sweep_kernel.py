"""CPU tests for molecular replay using synthetic fully attributed graphs."""

from __future__ import annotations

import copy
import csv
import importlib.util
import unittest
from pathlib import Path

import networkx as nx
import yaml

from grapher.models.grapher import attributed_diversification as molecular
from grapher.models.grapher.molecular_sweep import options_for, replay_one
from grapher.properties.summary import SummaryConfig
from grapher.rewiring_mlp.attributed.data import GraphCategoryVocabulary, GraphletBasis
from grapher.rewiring_mlp.generic.basis import TopologyGraphletBasis
from grapher.rewiring_mlp.generic.graphlets import (
    extract_topology_graphlet_counts,
    extract_topology_graphlet_target,
    topology_orbit_count_vector_from_counts,
)

ROOT = Path(__file__).resolve().parents[1]


def plan(dataset):
    with (ROOT / "GraphES_molecular_sweep_plan.csv").open(newline="") as f:
        return {r["arm"]: r for r in csv.DictReader(f) if r["dataset"] == dataset}


def base_options(dataset):
    path = ROOT / "configs/experiments/grapher_paper_ablation" / f"{dataset}_seed_41_paired.yaml"
    return yaml.safe_load(path.read_text())["grapher"]["attributed_diversification"]


def molecule(chord=False):
    graph = nx.cycle_graph(6)
    if chord:
        graph.add_edge(0, 3)
    nx.set_node_attributes(graph, 6, "atomic_num")
    nx.set_edge_attributes(graph, 1, "bond_type")
    graph.edges[0, 1]["bond_type"] = 2
    return graph


def incident_types(g, node):
    return sorted((g.nodes[j]["atomic_num"], g.edges[node, j]["bond_type"]) for j in g[node])


def frozen_inputs(graph, index=7):
    summary = SummaryConfig(
        graphlet_history=True,
        graphlet_k_min=3,
        graphlet_k_max=4,
        graphlet_backend="exact",
        clustering_summary=False,
    )
    top = TopologyGraphletBasis.from_config(summary)
    vocab = GraphCategoryVocabulary.from_graphs(
        [graph], {"node_attribute": "atomic_num", "edge_attribute": "bond_type"}
    )
    typed = GraphletBasis.fit_from_graphs([graph], summary, vocabulary=vocab, attributed=True)
    h, m = extract_topology_graphlet_target(graph, graphlet_basis=top, summary_config=summary)
    orbits = topology_orbit_count_vector_from_counts(
        extract_topology_graphlet_counts(graph, graphlet_basis=top),
        num_nodes=len(graph),
        num_edges=graph.number_of_edges(),
    )
    th, tm = molecular._typed_graphlet_summary(graph, typed, summary)
    return dict(
        topology_prediction=dict(
            graph_index=index, graphlet_histogram=h, graphlet_mass=m, orbit_mean_counts=orbits
        ),
        attribute_prediction=dict(
            graph_index=index, typed_graphlet_histogram=th, typed_graphlet_mass=tm
        ),
        topology_basis=top,
        typed_basis=typed,
        topology_summary_config=summary,
        typed_summary_config=summary,
        vocabulary=vocab,
    )


class SweepConfiguration(unittest.TestCase):
    def test_malformed_experiment_plan_is_rejected(self):
        base = base_options("zinc")
        candidates = plan("zinc")
        for name, changes in (
            ("B1", dict(max_steps="2")),
            ("B2", dict(temperature_start="0", temperature_end="0")),
            ("typed_only", dict(typed_graphlet_weight="0.50")),
            ("no_worsening", dict(step_and_initial_relative_allowance="0.25")),
        ):
            with self.subTest(arm=name), self.assertRaises(ValueError):
                options_for(base, dict(candidates[name], **changes))

    def test_controls_change_only_the_declared_settings(self):
        for dataset in ("zinc", "qm9"):
            base = base_options(dataset)
            original = copy.deepcopy(base)
            for name, arm in plan(dataset).items():
                if name in ("T", "TR"):
                    continue
                with self.subTest(dataset=dataset, arm=name):
                    cfg = options_for(base, arm)
                    for key in (
                        "proposal_budget",
                        "valid_candidate_budget",
                        "preserve_connectivity",
                        "strict_same_bond",
                        "preserve_neighbor_atom_type_by_bond_type",
                        "rdkit_candidate_filter",
                        "normalization",
                        "reject_revisited_states",
                    ):
                        self.assertEqual(cfg[key], original[key])
                    for key in ("min_steps", "max_steps"):
                        self.assertEqual(cfg["random_steps"][key], int(arm[key]))
                    for key, value in original["guidance"].items():
                        self.assertAlmostEqual(cfg["guidance"][key], float(arm[key]))
                        if arm["weight_group"] == "default":
                            self.assertEqual(cfg["guidance"][key], value)
                    self.assertAlmostEqual(sum(cfg["guidance"].values()), 1.9)
                    soft, trust = cfg["soft_selection"], cfg["target_trust_region"]
                    self.assertEqual(soft["temperature_schedule"], "constant")
                    for key in ("temperature_start", "temperature_end"):
                        self.assertEqual(soft[key], float(arm[key]))
                    self.assertTrue(trust["enabled"])
                    absolute, relative = (0, 0) if name == "no_worsening" else (0.02, 0.25)
                    self.assertEqual(soft["max_target_worsening"], absolute)
                    self.assertEqual(trust["absolute_worsening"], absolute)
                    self.assertEqual(soft["max_relative_target_worsening"], relative)
                    self.assertEqual(trust["relative_worsening"], relative)
                    self.assertEqual(base, original)


@unittest.skipUnless(importlib.util.find_spec("rdkit"), "RDKit is needed for strict molecular replay")
class MolecularSweepTests(unittest.TestCase):
    def setUp(self):
        self.base = base_options("zinc")
        self.arms = plan("zinc")

    def run_arm(self, graph, name, inputs):
        return replay_one(
            graph, config=options_for(self.base, self.arms[name]), seed=41, index=7, **inputs
        )

    def test_zero_budget_preserves_the_saved_attributes(self):
        graph = molecule()
        result, row = self.run_arm(graph, "T", frozen_inputs(graph))
        self.assertEqual(
            (row["planned_budget"], row["requested_steps"], row["accepted_steps"]), (0, 0, 0)
        )
        self.assertEqual(row["stop_reason"], "zero_budget")
        self.assertEqual(result.graph["sample_id"], "41:7")
        self.assertEqual(dict(graph.nodes(data=True)), dict(result.nodes(data=True)))
        self.assertEqual(dict(graph.edges), dict(result.edges))

    def test_fixed_budgets_share_a_trajectory_and_preserve_local_structure(self):
        graph = molecule()
        original = graph.copy()
        inputs = frozen_inputs(graph)
        _, longest = self.run_arm(graph, "B4", inputs)
        self.assertEqual(longest["accepted_steps"], 4)
        for b in range(1, 5):
            result, row = self.run_arm(graph, f"B{b}", inputs)
            self.assertEqual(row["rewiring_seed"], longest["rewiring_seed"])
            self.assertEqual(row["planned_budget"], b)
            self.assertEqual(row["requested_steps"], b)
            self.assertEqual(row["accepted_steps"], b)
            self.assertEqual(row["trace"], longest["trace"][:b])
            self.assertTrue(nx.is_connected(result))
            self.assertTrue(row["source_rdkit_valid"] and row["final_rdkit_valid"])
            self.assertEqual(dict(result.degree()), dict(original.degree()))
            self.assertTrue(nx.utils.graphs_equal(graph, original))
            for node in graph:
                self.assertEqual(result.nodes[node]["atomic_num"], original.nodes[node]["atomic_num"])
                self.assertEqual(incident_types(result, node), incident_types(original, node))

    def test_non_worsening_rejects_candidates_and_accepts_ties(self):
        graph = molecule(chord=True)
        _, row = self.run_arm(graph, "no_worsening", frozen_inputs(graph))
        self.assertGreater(row["candidate_search_totals"]["step_worsening_rejections"], 0)
        self.assertGreater(row["accepted_steps"], 0)
        for step in row["trace"]:
            self.assertLessEqual(step["energy_after"], step["energy_before"] + 1e-12)
            self.assertLessEqual(step["energy_after"], row["initial_energy"] + 1e-12)

    def test_temperature_reaches_every_selection(self):
        graph = molecule()
        inputs = frozen_inputs(graph)
        for name in ("tau_0.125", "tau_0.25", "B2", "tau_1", "tau_2"):
            _, row = self.run_arm(graph, name, inputs)
            self.assertEqual(
                [s["temperature"] for s in row["trace"]],
                [float(self.arms[name]["temperature_start"])] * 2,
            )

    def test_no_valid_move_and_disconnected_skip_are_distinct(self):
        graph = molecule()
        inputs = frozen_inputs(graph)
        for connected in (True, False):
            small = graph.subgraph([0, 1]).copy()
            if not connected:
                small.remove_edge(0, 1)
            result, row = self.run_arm(small, "B2", inputs)
            self.assertEqual(row["planned_budget"], 2)
            self.assertEqual(row["requested_steps"], 2 if connected else 0)
            self.assertEqual(row["accepted_steps"], 0)
            self.assertEqual(
                row["stop_reason"],
                (
                    "no_candidate_inside_structural_trust_region"
                    if connected
                    else "disconnected_source_skipped"
                ),
            )
            self.assertEqual(dict(small.nodes(data=True)), dict(result.nodes(data=True)))
            self.assertEqual(dict(small.edges), dict(result.edges))


if __name__ == "__main__":
    unittest.main()

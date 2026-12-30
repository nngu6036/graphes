"""Verified replay and held-out diagnostics for the two generic GraphES datasets."""
from __future__ import annotations

import argparse
import pickle
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import torch

import check_grapher_ablation_artifacts as check
import evaluate_grapher_prediction_diagnostics as diag
from grapher.experiments.learning_ablation import build_control_config, verify_manifest_files
from grapher.models.grapher.matched_ablation import _population, _refine_one, _same_invariants, _write
from grapher.rewiring_mlp.generic.data import normalize_topology_graph
from grapher.rewiring_mlp.generic.rewiring import propose_valid_topology_swaps, topology_state_key
from grapher.utils.networkx_pickle import load_trusted_networkx_pickle as load
from check_grapher_ablation_artifacts import artifact, read_json, require, sha256


def shuffle_indices(graphs, seed):
    """Random cyclic derangement within each node count, fixed for singleton groups."""
    groups = defaultdict(list)
    for i, graph in enumerate(graphs):
        groups[len(graph)].append(i)
    rng = np.random.default_rng([seed, 730001])
    indices = list(range(len(graphs)))
    for group in groups.values():
        rng.shuffle(group)
        for i, j in zip(group, group[1:] + group[:1]):
            indices[i] = j
    return indices


def random_swaps(graph, config, seed, budget):
    """Use the original proposal stream, without reading any target or energy."""
    g = normalize_topology_graph(graph)
    if len(g) > 1 and not nx.is_connected(g):
        return g, dict(accepted_steps=0, skipped=True, stop_reason="disconnected")
    rng = np.random.default_rng(seed + 510001)
    seen = {topology_state_key(g)}
    rows = []
    accepted = 0
    for _ in range(budget):
        actions, candidates, row = propose_valid_topology_swaps(
            g, proposal_budget=config["proposal_budget"],
            valid_candidate_budget=config["valid_candidate_budget"],
            preserve_connectivity=config["preserve_connectivity"], rng=rng,
            excluded_states=seen if config["reject_revisited_states"] else None)
        rows.append(row)
        if not actions:
            break
        g = candidates[actions[int(rng.integers(len(actions)))]]
        seen.add(topology_state_key(g))
        accepted += 1
    return g, dict(accepted_steps=accepted, skipped=False, proposals=rows,
                   stop_reason="budget" if accepted == budget else "no_valid_swap")


def read_source(a, cfg):
    a.kind = "matched"
    training, context = check.training(a, cfg)
    generation, _, receipt = check.verify_generation(a, cfg)
    check.verify_branches(a, cfg, generation, receipt, ["T", "TR"])
    if a.model == "full":
        require(a.source == a.generation_dir, "Full requires matched parent")
        return training, context, generation, "pre_realization_graphs"
    a.run_dir = a.source.parent.parent
    a.generation_dir = a.source
    control = build_control_config({"grapher": cfg}, a.dataset, a.model, a.seed)["grapher"]
    training, context = check.training(a, control)
    local = check.generation_identity(a, control, context)
    files = verify_manifest_files(a.source, local)
    require(files["sampled_basis_indices"] == generation["sampled_basis_indices"]["sha256"],
            "Training donor schedule differs from Full")
    check.subset(control["sample"], local["effective_sample_config"], "control.sample")
    require(not training["options"].get("graphlet_refinement", {}).get("enabled"),
            "Expected an unedited control")
    return training, context, local, "base_graphs"


def replay(a, cfg, context, generation, key, tr):
    ids = check.expected_ids(a)
    budget_path = artifact(tr, read_json(tr/"manifest.json")["diagnostics"], "TR diagnostics")
    budgets = read_json(budget_path)["per_graph"]
    require([b["sample_id"] for b in budgets] == ids, "TR ID order differs")
    graph_path = artifact(a.source, generation[key], key)
    pred_path = artifact(a.source, generation["predicted_structure_summaries"], "predictions")
    intent = dict(source=str(a.source), graph_sha256=sha256(graph_path),
                  predictions_sha256=sha256(pred_path), budget_sha256=sha256(budget_path),
                  budget=a.budget, policy=a.policy, model=a.model, config_sha256=sha256(a.config),
                  checkpoint_sha256=context["checkpoint_sha256"], seed=a.seed, count=len(ids),
                  implementation_sha256=sha256(Path(__file__)))
    out = a.output_dir
    if out.exists() or a.phase == "evaluate":
        meta = read_json(out/"manifest.json")
        require(meta["provenance"] == intent and meta["sample_ids"] == ids,
                "Replay inputs differ. Choose a fresh --study-tag.")
        for name in ("base_graphs", "diagnostics"):
            artifact(out, meta[name], name)
        print("Verified", out)
        return
    graphs = _population(load(graph_path), ids, key)
    preds = load(pred_path)
    require(len(preds) == len(ids) and all(p["graph_index"] == i for i,p in enumerate(preds)),
            "Summary index mismatch")
    order = shuffle_indices(graphs, a.seed) if a.policy == "shuffled" else list(range(len(ids)))
    if a.policy != "random":
        cp = a.run_dir/"train/checkpoints/grapher.pt"
        require(sha256(cp) == context["checkpoint_sha256"], "Changed checkpoint")
        try:
            state = torch.load(cp, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(cp, map_location="cpu")
        payload = state.get("structure_summary") or state["graphlet_summary"]
    reference = None
    if a.model == "full" and a.policy == "guided" and a.budget == "1:8":
        reference = load(artifact(tr, read_json(tr/"manifest.json")["base_graphs"], "TR"))
    outputs, rows = [], []
    start = time.monotonic()
    for i, (source, b, j) in enumerate(zip(graphs, budgets, order)):
        steps = b["requested_steps"] if a.budget == "1:8" else 1
        require(1 <= steps <= 8, "Unexpected reference budget")
        seed = b["rewiring_seed"]
        tick = time.monotonic()
        if a.policy == "random":
            g, row = random_swaps(source, cfg["graphlet_refinement"]["refiner"], seed, steps)
        else:
            g, row = _refine_one(source, preds[j], payload, cfg, seed, i, steps)
        elapsed = time.monotonic() - tick
        _same_invariants(source, g, connectivity=True, label=ids[i])
        require(not g.is_multigraph() and not g.is_directed() and not nx.number_of_selfloops(g), ids[i])
        if reference is not None:
            require(topology_state_key(g) == topology_state_key(reference[i]), "TR replay mismatch "+ids[i])
        g.graph["sample_id"] = ids[i]
        outputs.append(g)
        rows.append(dict(row, graph_index=i, sample_id=ids[i], requested_steps=steps,
                         prediction_index=None if a.policy=="random" else j, rewiring_seed=seed,
                         changed=topology_state_key(source)!=topology_state_key(g), seconds=elapsed))
        if (i+1)%64 == 0:
            print(out.name, i+1, "/", len(ids), flush=True)
    duration = time.monotonic()-start
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/out.name
        stage.mkdir()
        with (stage/"base_graphs.pkl").open("wb") as f:
            pickle.dump(outputs, f, protocol=pickle.HIGHEST_PROTOCOL)
        _write(stage/"diagnostics.json", dict(per_graph=rows, failures=[],
            unshuffled_count=sum(i==j for i,j in enumerate(order)) if a.policy=="shuffled" else None,
            accepted_steps=sum(r["accepted_steps"] for r in rows), changed_count=sum(r["changed"] for r in rows)))
        meta = dict(format="graphes_guidance_v1", variant=out.name, generation_seed=a.seed,
                    provenance=intent, sample_ids=ids, requested_sample_ids=ids, failed_count=0,
                    completed_count=len(ids), requested_count=len(ids), failures=[], status="complete",
                    duration_seconds=duration, timing_scope="edit and invariant checks")
        for name, file in (("base_graphs","base_graphs.pkl"), ("diagnostics","diagnostics.json")):
            meta[name] = dict(path=file, sha256=sha256(stage/file))
        _write(stage/"manifest.json", meta)
        stage.rename(out)
    print("Saved", out)


def endpoint_errors(a, generation, key):
    graphs = load(artifact(a.source, generation[key], key))
    spectra = load(artifact(a.source, generation["sampled_spectra"], "spectra"))
    require(len(graphs) == len(spectra) == a.num_samples, "Spectrum/graph count mismatch")
    errors = []
    for g, pred in zip(graphs, spectra):
        mat = nx.to_numpy_array(g, weight=None, dtype=float)
        lam = np.linalg.eigvalsh(np.diag(mat.sum(axis=1)) - mat)
        errors.append(float(np.sqrt(np.mean((lam - np.asarray(pred)[:len(g)])**2))))
    return {"mean": float(np.mean(errors)), "per_graph": errors}


def main():
    p = diag.parser()
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--policy", choices=["random","guided","shuffled"])
    p.add_argument("--phase", default="all")
    p.add_argument("--budget", default="1:8")
    a = p.parse_args()
    if a.dry_run:
        return
    cfg = check.config_options(a.config)
    tr = a.generation_dir/"ablations/TR"
    training, context, generation, key = read_source(a, cfg)
    if a.verify_only:
        print("Verified matched reference", a.generation_dir)
        return
    if a.policy:
        replay(a, cfg, context, generation, key, tr)
    else:
        require(a.noise_repeats>0 and all(0<t<1 for t in a.times), "Invalid diagnostic settings")
        result = diag.heldout_diagnostics(a, training, context)
        result["model"] = a.model
        result["threshold_spectrum_rmse"] = endpoint_errors(a, generation, key)
        path = a.output_dir/"heldout_prediction_diagnostics.json"
        if path.exists():
            old = read_json(path)
            require(old["protocol"] == result["protocol"] and old["provenance"] == context,
                    "Changed diagnostics. Use a new --study-tag.")
        diag.write(path, result)
        print("Saved", path)


if __name__ == "__main__":
    main()

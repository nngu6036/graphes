#!/usr/bin/env python3
"""Replay strict molecular swaps on saved GraphES samples. No model sampling or training.
Only use your own trusted GraphES pickles and checkpoints. Default is a read-only plan.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import pickle
import re
import shutil
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import check_grapher_ablation_artifacts as check
from check_grapher_ablation_artifacts import artifact, digest, read_json, require, sha256, write_json
import run_grapher_paper_experiments as paper
import summarize_grapher_ablation as saved
import molecular_swap_audit as audit

# Molecular ablation settings are local to this runner. Values are serialized
# as strings to preserve the original per-arm manifest fields exactly.
SWEEP_DEFAULTS = {
    "status": "new matched replay",
    "planned_seeds": "41 42 43 44 45",
    "requests_per_seed": "10000",
    "source": "T",
    "min_steps": "2",
    "max_steps": "2",
    "temperature_schedule": "constant",
    "temperature_start": "0.5",
    "temperature_end": "0.5",
    "weight_group": "default",
    "topology_graphlet_weight": "0.5",
    "topology_graphlet_mass_weight": "0.05",
    "topology_orbit_weight": "0.25",
    "typed_graphlet_weight": "1.0",
    "typed_graphlet_mass_weight": "0.1",
    "strict_typed_mask": "True",
    "rdkit_candidate_filter": "True",
    "step_and_initial_absolute_allowance": "0.02",
    "step_and_initial_relative_allowance": "0.25",
    "comparator": "T",
}

DATASET_SETTINGS = {
    "zinc": {
        "proposal_budget": "256",
        "valid_candidate_budget": "96",
        "note": "Use strict paired series. Verify per-seed FCD and NSPDK.",
    },
    "qm9": {
        "proposal_budget": "128",
        "valid_candidate_budget": "48",
        "note": "Confirm QM9 seed 42 evaluation. Report only complete paired seeds.",
    },
}

# Each entry overrides the shared defaults for one comparison.
ARM_SETTINGS = {
    "T": {
        "role": "budget zero",
        "status": "saved endpoint",
        "min_steps": "0",
        "max_steps": "0",
        "temperature_schedule": "",
        "temperature_start": "",
        "temperature_end": "",
        "weight_group": "",
        "topology_graphlet_weight": "",
        "topology_graphlet_mass_weight": "",
        "topology_orbit_weight": "",
        "typed_graphlet_weight": "",
        "typed_graphlet_mass_weight": "",
        "proposal_budget": "",
        "valid_candidate_budget": "",
        "strict_typed_mask": "False",
        "rdkit_candidate_filter": "False",
        "step_and_initial_absolute_allowance": "",
        "step_and_initial_relative_allowance": "",
        "comparator": "",
    },
    "TR": {
        "role": "original random budget and annealing",
        "status": "saved endpoint",
        "source": "archived TR",
        "min_steps": "1",
        "max_steps": "4",
        "temperature_schedule": "linear",
        "temperature_start": "0.75",
        "temperature_end": "0.25",
    },
    "B1": {
        "role": "budget",
        "min_steps": "1",
        "max_steps": "1",
    },
    "B2": {
        "role": "budget and shared weight/temperature reference",
    },
    "B3": {
        "role": "budget",
        "min_steps": "3",
        "max_steps": "3",
    },
    "B4": {
        "role": "budget",
        "min_steps": "4",
        "max_steps": "4",
    },
    "topology_only": {
        "role": "weight",
        "weight_group": "topology_only",
        "topology_graphlet_weight": "1.1875",
        "topology_graphlet_mass_weight": "0.11875",
        "topology_orbit_weight": "0.59375",
        "typed_graphlet_weight": "0.0",
        "typed_graphlet_mass_weight": "0.0",
        "comparator": "B2",
    },
    "typed_only": {
        "role": "weight",
        "weight_group": "typed_only",
        "topology_graphlet_weight": "0.0",
        "topology_graphlet_mass_weight": "0.0",
        "topology_orbit_weight": "0.0",
        "typed_graphlet_weight": "1.727272727",
        "typed_graphlet_mass_weight": "0.172727273",
        "comparator": "B2",
    },
    "no_orbit": {
        "role": "weight",
        "weight_group": "no_orbit",
        "topology_graphlet_weight": "0.575757576",
        "topology_graphlet_mass_weight": "0.057575758",
        "topology_orbit_weight": "0.0",
        "typed_graphlet_weight": "1.151515152",
        "typed_graphlet_mass_weight": "0.115151515",
        "comparator": "B2",
    },
    "typed_double": {
        "role": "weight",
        "weight_group": "typed_double",
        "topology_graphlet_weight": "0.316666667",
        "topology_graphlet_mass_weight": "0.031666667",
        "topology_orbit_weight": "0.158333333",
        "typed_graphlet_weight": "1.266666667",
        "typed_graphlet_mass_weight": "0.126666667",
        "comparator": "B2",
    },
    "tau_0.125": {
        "role": "temperature",
        "temperature_start": "0.125",
        "temperature_end": "0.125",
        "comparator": "B2",
    },
    "tau_0.25": {
        "role": "temperature",
        "temperature_start": "0.25",
        "temperature_end": "0.25",
        "comparator": "B2",
    },
    "tau_1": {
        "role": "temperature",
        "temperature_start": "1",
        "temperature_end": "1",
        "comparator": "B2",
    },
    "tau_2": {
        "role": "temperature",
        "temperature_start": "2",
        "temperature_end": "2",
        "comparator": "B2",
    },
    "no_worsening": {
        "role": "optional mechanism test",
        "status": "optional matched replay",
        "step_and_initial_absolute_allowance": "0",
        "step_and_initial_relative_allowance": "0",
        "comparator": "B2",
    },
}

DATASET_ARMS = {
    "zinc": (
        "T", "TR", "B1", "B2", "B3", "B4",
        "topology_only", "typed_only", "no_orbit", "typed_double", "tau_0.125", "tau_0.25",
        "tau_1", "tau_2", "no_worsening",
    ),
    "qm9": (
        "T", "TR", "B1", "B2", "B3", "B4",
        "topology_only", "typed_only", "tau_0.25", "tau_1",
    ),
}
SUBSETS = ("reference", "budgets", "weights", "temperature", "non-worsening", "all")
DATASETS = ("zinc", "qm9")
BASE = ("T", "TR")
PRED = ("predicted_topology_summaries", "predicted_typed_graphlet_summaries")
DIAG = "attributed_diversification_diagnostics"
KEYS = ("validity_rate", "uniqueness_rate", "novelty_rate", "fcd", "nspdk_mmd")
REPORTS = ("molecular_evaluation_metrics.json", "qed/qed_metrics.json", "evaluation_status.json")


def select(dataset, group):
    plan = [
        dict(SWEEP_DEFAULTS, **DATASET_SETTINGS[dataset], dataset=dataset, arm=name)
        for name in DATASET_ARMS[dataset]
    ]
    for row in plan:
        row.update(ARM_SETTINGS[row["arm"]])
    arms = {r["arm"]: r for r in plan}
    expected = set(BASE) | {"B1", "B2", "B3", "B4", "topology_only", "typed_only", "tau_0.25", "tau_1"}
    if dataset == "zinc":
        expected.update(["no_orbit", "typed_double", "tau_0.125", "tau_2", "no_worsening"])
    require(
        len(plan) == len(arms) and set(arms) == expected,
        "Missing, duplicate or unsupported arm in sweep plan",
    )
    if group == "all":
        return arms
    chosen = set(BASE)
    if group == "budgets":
        chosen.update(["B1", "B2", "B3", "B4"])
    elif group != "reference":
        chosen.add("B2")
        role = {
            "non-worsening": "optional mechanism test",
            "weights": "weight",
            "temperature": "temperature",
        }[group]
        chosen.update(k for k, v in arms.items() if v["role"] == role)
    return {k: v for k, v in arms.items() if k in chosen}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("check", "summary", *SUBSETS))
    p.add_argument("--datasets", nargs="+", choices=DATASETS)
    p.add_argument("--seeds", type=int, nargs="+", default=list(map(int, SWEEP_DEFAULTS["planned_seeds"].split())))
    p.add_argument(
        "--phase",
        choices=("all", "replay", "evaluate"),
        default="all",
        help="replay saves graph branches only; evaluate requires previously saved branches",
    )
    p.add_argument("--subset", choices=SUBSETS, default="all", help="Select branches for summary only")
    p.add_argument("--execute", action="store_true")
    p.add_argument(
        "--plot",
        action="store_true",
        help="Save a budget trade-off PDF with the summary (requires matplotlib)",
    )
    p.add_argument("--num-samples", type=int, default=int(SWEEP_DEFAULTS["requests_per_seed"]), help="Must match saved generation count")
    p.add_argument(
        "--chunk-size", type=int, default=128, help="Number of complete molecules per resume checkpoint"
    )
    p.add_argument("--device", default="cuda:0", help="FCD device; swaps run on CPU")
    p.add_argument("--reference-split", choices=("val", "test"), default="test")
    p.add_argument("--study-tag", default="molecular_v1")
    p.add_argument("--report-root", type=Path, default=Path("outputs/ablations/grapher_missing"))
    p.add_argument("--output-root", type=Path, default=Path("outputs/baselines"))
    p.add_argument("--dataset-root", type=Path, default=Path("outputs/datasets"))
    p.add_argument("--orca-executable", default=os.getenv("ORCA_EXEC", "/home/quang/orca/orca.out"))
    a = p.parse_args(argv)
    if a.task != "summary" and a.subset != "all":
        p.error("--subset is for summary only")
    if a.task in ("summary", "check") and a.phase != "all":
        p.error("Do not combine check or summary with --phase")
    a.group = a.subset if a.task == "summary" else ("all" if a.task == "check" else a.task)
    a.datasets = a.datasets or (["zinc"] if a.group == "non-worsening" else list(DATASETS))
    if a.group == "non-worsening" and "qm9" in a.datasets:
        p.error("The non-worsening control is defined for ZINC only")
    if (
        len(set(a.datasets)) != len(a.datasets)
        or len(set(a.seeds)) != len(a.seeds)
        or not set(a.seeds) <= set(map(int, SWEEP_DEFAULTS["planned_seeds"].split()))
    ):
        p.error("Use unique dataset names and unique configured seeds 41–45")
    if a.chunk_size < 1 or a.num_samples < 1 or not re.fullmatch("[a-zA-Z0-9_-]+", a.study_tag):
        p.error("Invalid study tag or sample/chunk count")
    for k in ("report_root", "dataset_root", "output_root"):
        setattr(a, k, getattr(a, k).expanduser().resolve())
    a.reference_run_template = "seed_{seed}_{dataset}_grapher_final_{profile}_g345_v2"
    a.generation_tag = "paper_ablation_v1"
    return a


def folder(a, ds):
    return a.report_root / a.study_tag / ds / f"n_{a.num_samples}"


def checked_parent(a, ds, seed):
    _, run, gen, config = paper.reference(a, ds, seed)
    current = SimpleNamespace(
        dataset=ds,
        serialized_dataset=paper.SERIALIZED[ds],
        dataset_root=a.dataset_root,
        run_dir=run,
        generation_dir=gen,
        config=config,
        seed=seed,
        num_samples=a.num_samples,
        kind="molecular",
    )
    cfg = check.config_options(config)
    require(cfg["train"]["epochs"] == 200, "Expected a final 200-epoch paper checkpoint")
    generation, context, receipt = check.verify_generation(current, cfg)
    branches = check.verify_branches(current, cfg, generation, receipt, list(BASE))
    common = dict(
        context,
        source_generation_manifest_sha256=sha256(gen / "manifest.json"),
        branch_manifest_sha256=branches,
        identity_scheme="verified_parent_list_order",
    )
    paths = {
        k: artifact(gen, generation[k], k) for k in ("pre_refinement_graphs", "base_graphs", *PRED, DIAG)
    }
    train = run / "train"
    cp = artifact(train, read_json(train / "manifest.json")["checkpoint"], "metadata checkpoint")
    require(sha256(cp) == common["checkpoint_sha256"], "Checkpoint mismatch")
    return SimpleNamespace(
        paths=paths,
        cfg=cfg["attributed_diversification"],
        common=common,
        checkpoint=cp,
        ids=check.expected_ids(current),
        gen=gen,
        seed=seed,
    )


def load_replay(parent):
    from grapher.models.grapher.molecular_sweep import metadata
    from grapher.models.grapher.matched_ablation import _population
    from grapher.utils.networkx_pickle import load_trusted_networkx_pickle as load

    graphs = _population(load(parent.paths["pre_refinement_graphs"]), parent.ids, "saved molecular T")
    top, typed = [load(parent.paths[k]) for k in PRED]
    import numpy as np
    from grapher.rewiring_mlp.generic.graphlets import TOPOLOGY_ORBIT_WIDTH

    kwargs = metadata(parent.checkpoint)
    tb, ab = kwargs["topology_basis"], kwargs["typed_basis"]
    widths = (
        dict(
            graphlet_histogram=tb.width,
            graphlet_mass=len(tb.sizes),
            orbit_mean_counts=TOPOLOGY_ORBIT_WIDTH,
        ),
        dict(typed_graphlet_histogram=ab.width, typed_graphlet_mass=len(ab.sizes)),
    )
    for name, values, fields in zip(PRED, (top, typed), widths):
        require(
            len(values) == len(graphs) and all(v["graph_index"] == i for i, v in enumerate(values)),
            f"Bad frozen prediction count/order for {name}",
        )
        for sid, row in zip(parent.ids, values):
            for key, width in fields.items():
                x = np.asarray(row.get(key), dtype=np.float64)
                require(
                    x.shape == (width,) and np.isfinite(x).all(),
                    f"Invalid {key} at {sid} in {name}. Expected {width} finite values.",
                )
    return SimpleNamespace(graphs=graphs, top=top, typed=typed, kwargs=kwargs)


def diagnostic_rows(parent, tag):
    if tag == "T":
        return [
            dict(
                sample_id=sid,
                graph_index=i,
                accepted_steps=0,
                requested_steps=0,
                planned_budget=0,
                stop_reason="unedited",
                changed=False,
            )
            for i, sid in enumerate(parent.ids)
        ]
    rows = read_json(parent.paths[DIAG])["per_graph"]
    require(len(rows) == len(parent.ids), "Incomplete TR diagnostics")
    for i, (sid, r) in enumerate(zip(parent.ids, rows)):
        require(
            r.get("graph_index") == i
            and r.get("sample_id", sid) == sid
            and 0 <= r["accepted_steps"] <= r["requested_steps"] <= 4,
            "TR diagnostic alignment or budget mismatch",
        )
        r["sample_id"] = sid
    return rows


def code_hashes(files):
    return {k: sha256(ROOT / k) for k in files}


def intent(parent, arm, cfg):
    modules = ["scripts/run_molecular_sweep.py", "scripts/check_grapher_ablation_artifacts.py"]
    if arm["arm"] not in BASE:
        modules += [
            "src/grapher/models/grapher/" + name + ".py"
            for name in ("molecular_sweep", "attributed_diversification", "matched_ablation")
        ]
        modules += [
            "src/grapher/rewiring_mlp/" + name + ".py"
            for name in ("generic/graphlets", "generic/basis", "attributed/data", "molecular/graph_io")
        ]
    return dict(
        arm=arm,
        options=cfg,
        parent=parent.common,
        code=code_hashes(modules),
        random_stream="archive" if arm["arm"] in BASE else "seed,index,620001",
    )


def verify_saved(out, spec, ids):
    meta = read_json(out / "manifest.json")
    require(
        meta["study_signature"] == digest(spec) and meta["provenance"] == spec,
        f"Different parent, settings or replay code at {out}. Use a fresh --study-tag.",
    )
    require(
        meta["format"] == "graphes_molecular_sweep_v1"
        and meta["variant"] == out.name == spec["arm"]["arm"]
        and meta["generation_seed"] == spec["parent"]["seed"]
        and meta["shared_context"] == spec["parent"]
        and meta["status"] == "complete"
        and meta["completed_count"] == meta["requested_count"] == len(ids)
        and meta["sample_ids"] == ids == meta["requested_sample_ids"]
        and not meta["failures"],
        f"Incomplete branch {out}",
    )
    for key, path in (("base_graphs", "base_graphs.pkl"), ("diagnostics", "diagnostics.json")):
        require(meta[key]["path"] == path, f"Unexpected {key} path in {out}")
        artifact(out, meta[key], key)
    return meta


def replay_chunks(parent, loaded, spec, out, size):
    """Commit completed chunks atomically. No redraw or omission after a failure."""
    from grapher.models.grapher.molecular_sweep import replay_one
    from grapher.utils.networkx_pickle import load_trusted_networkx_pickle as load

    work = out.parent / ("." + out.name + ".work")
    work.mkdir(exist_ok=True)
    sign = digest(spec)
    intent_path = work / "resume.json"
    if intent_path.exists():
        prev = read_json(intent_path)
        require(prev["signature"] == sign, f"Conflicting interrupted arm {work}. Use a fresh tag.")
        size = prev["chunk_size"]
    else:
        write_json(intent_path, dict(signature=sign, chunk_size=size))
    graphs, rows = [], []
    for lo in range(0, len(parent.ids), size):
        hi = min(lo + size, len(parent.ids))
        dest = work / f"{lo}_{hi}"
        if dest.exists():
            rec = read_json(dest / "receipt.json")
            require(rec["signature"] == sign and rec["ids"] == parent.ids[lo:hi], "Stale resume data")
            block = load(artifact(dest, rec["block"], "saved chunk"))
        else:
            block = []
            for i in range(lo, hi):
                try:
                    block.append(
                        replay_one(
                            loaded.graphs[i],
                            seed=parent.seed,
                            index=i,
                            config=spec["options"],
                            topology_prediction=loaded.top[i],
                            attribute_prediction=loaded.typed[i],
                            **loaded.kwargs,
                        )
                    )
                except Exception as exc:
                    raise RuntimeError(f"{out.name} stopped at sample {parent.ids[i]}: {exc}") from exc
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                stage = Path(tmp) / "chunk"
                stage.mkdir()
                blob = stage / "chunk.pkl"
                with blob.open("wb") as f:
                    pickle.dump(block, f, protocol=pickle.HIGHEST_PROTOCOL)
                write_json(
                    stage / "receipt.json",
                    dict(
                        signature=sign,
                        ids=parent.ids[lo:hi],
                        block=dict(path=blob.name, sha256=sha256(blob)),
                    ),
                )
                stage.rename(dest)
        require(len(block) == hi - lo, "Wrong resume chunk size")
        for sid, (g, r) in zip(parent.ids[lo:hi], block):
            require(sid == g.graph["sample_id"] == r["sample_id"], "Changed resume ID")
            graphs.append(g)
            rows.append(r)
        print(f"{out.name} {hi}/{len(parent.ids)}", flush=True)
    return graphs, rows


def publish(parent, loaded, spec, out, size):
    from grapher.models.grapher.matched_ablation import _plain

    tag = out.name
    if tag in BASE:
        rows = diagnostic_rows(parent, tag)
    else:
        graphs, rows = replay_chunks(parent, loaded, spec, out, size)
    require(
        sha256(parent.gen / "manifest.json") == parent.common["source_generation_manifest_sha256"],
        "Parent changed during replay",
    )
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        file = stage / "base_graphs.pkl"
        if tag in BASE:
            src = parent.paths["pre_refinement_graphs" if tag == "T" else "base_graphs"]
            shutil.copyfile(src, file)
            require(sha256(src) == sha256(file), "Reference copy differs")
        else:
            with file.open("wb") as f:
                pickle.dump(graphs, f, protocol=pickle.HIGHEST_PROTOCOL)
        diag = stage / "diagnostics.json"
        with diag.open("w", encoding="utf-8") as f:
            json.dump(
                {"per_graph": _plain(rows), "failures": []}, f, allow_nan=False, separators=(",", ":")
            )
        meta = dict(
            format="graphes_molecular_sweep_v1",
            variant=tag,
            generation_seed=parent.seed,
            study_signature=digest(spec),
            provenance=spec,
            shared_context=parent.common,
            sample_ids=parent.ids,
            requested_sample_ids=parent.ids,
            requested_count=len(rows),
            completed_count=len(rows),
            failed_count=0,
            failures=[],
            status="complete",
            base_graphs=dict(path=file.name, sha256=sha256(file)),
            diagnostics=dict(path=diag.name, sha256=sha256(diag)),
        )
        write_json(stage / "manifest.json", meta)
        stage.rename(out)
    result = verify_saved(out, spec, parent.ids)
    if tag not in BASE:
        shutil.rmtree(out.parent / ("." + tag + ".work"))
    return result


def checked_metrics(branch, split, count):
    status = read_json(branch / f"evaluation_{split}" / "evaluation_status.json")
    require(status["status"] == "complete", f"Evaluation is incomplete: {branch}")
    folder = branch / f"evaluation_{split}"
    raw = read_json(folder / REPORTS[0])
    proto = raw["protocol"]
    values, counts, protocol = saved._molecular_metrics(raw, folder)
    require(
        counts["evaluated_count"] == count
        and counts["valid_count"] + counts["invalid_count"] == count
        and proto["strict_raw_metrics"]
        and proto["validity_denominator_complete"]
        and proto["metric_molecule_source"] == "raw_valid"
        and counts["valid_count"] == counts["metric_population_count"] == counts["fcd_population_count"]
        and proto["nspdk"]["backend"] == "hogdiff_eden_neighborhood_pair_linear_mmd"
        and proto["nspdk"]["complexity"] == 4
        and proto["nspdk"]["bond_label_mode"] == "hogdiff"
        and proto["fcd"]["generated_smiles_source"] == "raw_valid"
        and all(saved._finite(values.get(k)) is not None for k in KEYS),
        f"Metric population, protocol or required scores missing at {folder}",
    )
    return values, counts, digest(protocol)


def evaluate(a, ds, seed, branch, meta, *, cached_only=False):
    folder = branch / f"evaluation_{a.reference_split}"
    receipt = folder / "sweep_receipt.json"
    settings = dict(
        arm=meta["study_signature"],
        graph=meta["base_graphs"]["sha256"],
        split=a.reference_split,
        code=code_hashes(
            [
                "scripts/" + x + ".py"
                for x in (
                    "run_grapher_paper_experiments",
                    "evaluate_generated_molecules",
                    "evaluate_qed",
                )
            ]
        ),
    )
    if receipt.exists():
        old = read_json(receipt)
        require(
            old["settings"] == settings and old["reports"] == {f: sha256(folder / f) for f in REPORTS},
            f"Stale or changed evaluation at {folder}. Choose a fresh --study-tag.",
        )
        result = checked_metrics(branch, a.reference_split, a.num_samples)
        require(result[2] == old["protocol"], f"Inconsistent report at {folder}")
        return result
    require(
        not cached_only,
        f"Missing evaluation receipt for {branch}. Run this subset with --phase evaluate.",
    )
    paper.evaluation(a, ds, seed, branch, branch.name)
    result = checked_metrics(branch, a.reference_split, a.num_samples)
    require(
        sha256(branch / "base_graphs.pkl") == settings["graph"], "Graph file changed during evaluation"
    )
    write_json(
        receipt,
        dict(settings=settings, protocol=result[2], reports={f: sha256(folder / f) for f in REPORTS}),
    )
    return result


def diagnostics(branch, meta):
    rows = read_json(branch / "diagnostics.json")["per_graph"]
    require([r["sample_id"] for r in rows] == meta["sample_ids"], "Unmatched trajectory IDs")
    cells = Counter()
    simple = []
    for r in rows:
        b, k = r["requested_steps"], r["accepted_steps"]
        cells[(r.get("planned_budget", "archived"), b, k, r.get("stop_reason", "unrecorded"))] += 1
        trace = r.get("trace") or []
        c = audit.numbers(t.get("candidates_inside_trust_region") for t in trace)
        e = [
            (t["energy_before"], t["energy_after"])
            for t in trace
            if len(audit.numbers([t.get("energy_before"), t.get("energy_after")])) == 2
        ]
        energy = audit.numbers([r.get("initial_energy"), r.get("final_energy")])
        simple.append(
            dict(
                accepted_steps=k,
                requested_steps=b,
                changed=int(r["changed"]) if type(r.get("changed")) is bool else None,
                moves_with_energy=len(e),
                worsening_moves=sum(y > x + 1e-12 for x, y in e),
                single_candidate=c.count(1),
                candidate_counts_measured=len(c),
                energy_change=energy[1] - energy[0] if len(energy) == 2 else None,
            )
        )
    stats = audit.summarize(simple)
    return {k: v for k, v in stats.items() if k not in ["mean_" + k for k in audit.DRIFT]}, cells


def stats(vals):
    measured = audit.numbers(vals)
    return dict(
        n=len(measured),
        mean=statistics.fmean(measured) if measured else None,
        sd=statistics.stdev(measured) if len(measured) > 1 else None,
    )


def summarize(a, ds, arms, records, swaps):
    """Per-run metrics and paired differences, never per-molecule FCD or MMD."""
    root = (
        folder(a, ds)
        / "summaries"
        / a.reference_split
        / a.group
        / ("seeds_" + "_".join(map(str, a.seeds)))
    )
    root.mkdir(parents=True, exist_ok=True)
    means, paired, deltas = [], [], []
    index = {(r["arm"], r["seed"]): r for r in records}
    require(len(index) == len(arms) * len(a.seeds), "Missing samples for summary")
    metrics = [k for k in records[0] if k not in ("dataset", "arm", "seed", "comparator")]
    for name, arm in arms.items():
        for metric in metrics:
            values = [index[name, seed][metric] for seed in a.seeds]
            means.append(dict(dataset=ds, arm=name, metric=metric, **stats(values)))
            compare = arm["comparator"]
            if not compare:
                continue
            diffs = []
            for seed, value in zip(a.seeds, values):
                before = index[compare, seed][metric]
                if value is not None and before is not None:
                    diffs.append(value - before)
                    deltas.append(
                        dict(
                            dataset=ds,
                            arm=name,
                            minus=compare,
                            seed=seed,
                            metric=metric,
                            difference=value - before,
                        )
                    )
            if diffs:
                paired.append(dict(dataset=ds, arm=name, minus=compare, metric=metric, **stats(diffs)))
    for filename, rows in (
        ("per_seed", records),
        ("means_and_sd", means),
        ("paired_contrasts", paired),
        ("per_seed_differences", deltas),
        ("accepted_swaps", swaps),
    ):
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            dest = Path(tmp) / (filename + ".csv")
            audit.table(dest, rows)
            os.replace(dest, root / dest.name)
    print(f"Saved {root}", flush=True)
    if a.plot:
        plot(root, ds, means)


def plot(root, ds, means):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    by = {(r["arm"], r["metric"]): r for r in means}
    tags = [x for x in ("T", "B1", "B2", "B3", "B4", "TR") if (x, "novelty_rate") in by]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    colors = {
        "T": "#202d42",
        "B1": "#4c8da6",
        "B2": "#147c73",
        "B3": "#5251a2",
        "B4": "#b34275",
        "TR": "#b45312",
    }
    markers = dict(zip(colors, "os^DPX"))
    for ax, key, label in zip(axes, ("fcd", "nspdk_mmd"), ("FCD", "NSPDK MMD")):
        for tag in tags:
            x = by[tag, "novelty_rate"]
            y = by[tag, key]
            color = colors[tag]
            ax.errorbar(
                100 * x["mean"],
                y["mean"],
                xerr=100 * (x["sd"] or 0),
                yerr=y["sd"] or 0,
                fmt=markers[tag],
                ms=7,
                color=color,
                alpha=0.86,
                capsize=3,
                label="B0 (T)" if tag == "T" else tag,
            )
        ax.set(xlabel="Novelty (%)", ylabel=label + " (lower is better)")
        ax.grid(alpha=0.16)
        ax.margins(0.18)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(tags), frameon=False)
    subtitle = "Mean ± sample SD" if by["T", "fcd"]["n"] > 1 else "Single seed"
    fig.suptitle(f"{ds.upper()}   |   Fixed budgets and archived TR   |   {subtitle}")
    fig.tight_layout(rect=(0, 0.08, 1, 0.98))
    fig.savefig(root / "budget_tradeoff.pdf")
    plt.close(fig)


def offline_branch(a, ds, seed, out, arm):
    """The summary and evaluate stages require only sweep outputs and evaluation inputs."""
    meta = read_json(out / "manifest.json")
    spec = meta["provenance"]
    ctx = spec["parent"]
    require(
        spec["arm"] == arm
        and ctx["dataset"] == ds
        and ctx["seed"] == seed
        and meta["shared_context"] == ctx
        and meta["variant"] == out.name,
        f"Unexpected metadata for {out}",
    )
    require(
        spec["code"] == intent(SimpleNamespace(common=ctx), arm, spec["options"])["code"],
        f"Changed replay code for {out}. Use the original checkout or a fresh study tag.",
    )
    if a.phase == "evaluate":
        for split in (a.reference_split, "train"):
            data = a.dataset_root / paper.SERIALIZED[ds] / (split + ".pkl")
            require(sha256(data) == ctx["dataset_split_sha256"][split], f"Changed {split} split")
    return verify_saved(out, spec, [f"{seed}:{i}" for i in range(a.num_samples)])


def run_seed(a, ds, seed, arms, records, swaps, protocols):
    offline = a.task == "summary" or a.phase == "evaluate"
    parent = None if offline else checked_parent(a, ds, seed)
    loaded = None
    if a.task == "check":
        diagnostic_rows(parent, "TR")
        load_replay(parent)
        print(f"Verified {ds} seed {seed}, {a.num_samples} matched molecules", flush=True)
        return
    root = folder(a, ds) / f"seed_{seed}"
    if offline:
        require(root.is_dir(), f"No saved sweep in {root}")
    else:
        root.mkdir(parents=True, exist_ok=True)
    shared = None
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, arm in arms.items():
            out = root / name
            if offline:
                meta = offline_branch(a, ds, seed, out, arm)
            else:
                from grapher.models.grapher.molecular_sweep import options_for

                spec = intent(parent, arm, options_for(parent.cfg, arm))
                if out.exists():
                    meta = verify_saved(out, spec, parent.ids)
                    print(f"Verified and reused {out}", flush=True)
                else:
                    if name not in BASE and loaded is None:
                        loaded = load_replay(parent)
                    meta = publish(parent, loaded, spec, out, a.chunk_size)
                    print("Copied" if name in BASE else "Rewired", out, flush=True)
            if shared is None:
                shared = meta["shared_context"]
            require(shared == meta["shared_context"], f"Unmatched input at {out}")
            if a.phase == "replay":
                continue
            metrics, counts, protocol = evaluate(a, ds, seed, out, meta, cached_only=a.task == "summary")
            protocols.add(protocol)
            require(len(protocols) == 1, "Incompatible evaluation protocols; cannot aggregate")
            summary, cells = diagnostics(out, meta)
            identity = dict(dataset=ds, seed=seed, arm=name)
            records.append(dict(identity, comparator=arm["comparator"], **metrics, **counts, **summary))
            for (b, r, k, stop), num in cells.items():
                swaps.append(
                    dict(
                        identity,
                        planned_budget=b,
                        requested_steps=r,
                        accepted_steps=k,
                        stop_reason=stop,
                        n=num,
                        fraction_of_all=num / a.num_samples,
                    )
                )


def main(argv=None):
    a = parse(argv)
    if not a.execute:
        print("PREVIEW ONLY. Add --execute. No training or reverse diffusion.")
    for ds in a.datasets:
        arms = select(ds, a.group)
        print(f"{ds}  seeds {a.seeds}  {a.num_samples} samples  {a.task} ({a.phase})", flush=True)
        if not a.execute:
            for k, v in arms.items():
                action = (
                    "verify parent"
                    if a.task == "check"
                    else (
                        "read results"
                        if a.task == "summary"
                        else (
                            "evaluate saved"
                            if a.phase == "evaluate"
                            else "copy archive" if k in BASE else "replay"
                        )
                    )
                )
                print(
                    f"  {k:16s} {action:16s} B={v['min_steps']}..{v['max_steps']} "
                    f"temperature={v['temperature_start'] or '-'}..{v['temperature_end'] or '-'}"
                )
            print("Output", folder(a, ds))
            continue
        records, swaps, protocols = [], [], set()
        for seed in a.seeds:
            run_seed(a, ds, seed, arms, records, swaps, protocols)
        if a.phase != "replay" and a.task != "check":
            summarize(a, ds, arms, records, swaps)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, check.Absent, RuntimeError, KeyError) as exc:
        raise SystemExit(f"Molecular sweep stopped: {exc}") from exc

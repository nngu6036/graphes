#!/usr/bin/env python3
"""Replay strict molecular swaps on saved GraphES samples. No model sampling or training.
Only use your own trusted GraphES pickles and checkpoints. Default is a read-only plan.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from functools import lru_cache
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

import molecular_swap_audit as audit

# Compact matched sensitivity study. Keep the original sampler and scoring constraints.
DEFAULT_SEEDS = {"zinc": [41, 42, 43], "qm9": [41]}
GROUPS = {
    "reference": ("T", "TR"),
    "budgets": ("T", "TR", "B1", "B2", "B3", "B4"),
    "weights": ("T", "B2", "topology_only", "typed_only"),
    "temperature": ("T", "B2", "tau_0.25", "tau_1"),
    "non-worsening": ("T", "B2", "no_worsening"),
}
SUBSETS = ("reference", "budgets", "weights", "temperature", "non-worsening", "all")
DATASETS = ("zinc", "qm9")
BASE = ("T", "TR")
PRED = ("predicted_topology_summaries", "predicted_typed_graphlet_summaries")
DIAG = "attributed_diversification_diagnostics"
KEYS = ("validity_rate", "uniqueness_rate", "novelty_rate", "fcd", "nspdk_mmd")
# Order: topology histogram, topology mass, orbit, typed histogram, typed mass.
WEIGHTS = {
    "default": (0.5, 0.05, 0.25, 1.0, 0.1),
    "topology_only": (1.1875, 0.11875, 0.59375, 0.0, 0.0),
    "typed_only": (0.0, 0.0, 0.0, 1.727272727, 0.172727273),
}


def select(dataset, group):
    names = (
        tuple(dict.fromkeys(x for items in GROUPS.values() for x in items))
        if group == "all"
        else GROUPS[group]
    )
    if dataset == "qm9":
        names = tuple(x for x in names if x in GROUPS["budgets"])
    arms = {}
    for name in names:
        b = 0 if name == "T" else int(name[1:]) if name.startswith("B") else 2
        temp = float(name[4:]) if name.startswith("tau_") else 0.5
        strict = name == "no_worsening"
        w = WEIGHTS.get(name, WEIGHTS["default"])
        arms[name] = dict(
            dataset=dataset,
            arm=name,
            min_steps=1 if name == "TR" else b,
            max_steps=4 if name == "TR" else b,
            temperature_schedule="linear" if name == "TR" else "constant",
            temperature_start=0.75 if name == "TR" else temp if b else None,
            temperature_end=0.25 if name == "TR" else temp if b else None,
            proposal_budget=256 if dataset == "zinc" else 128,
            valid_candidate_budget=96 if dataset == "zinc" else 48,
            topology_graphlet_weight=w[0],
            topology_graphlet_mass_weight=w[1],
            topology_orbit_weight=w[2],
            typed_graphlet_weight=w[3],
            typed_graphlet_mass_weight=w[4],
            step_and_initial_absolute_allowance=0 if strict else 0.02,
            step_and_initial_relative_allowance=0 if strict else 0.25,
            comparator="" if name == "T" else "T" if name in GROUPS["budgets"] else "B2",
        )
    return arms


def indices(ds, seed, n, total):
    # Fixed, nested uniform sample without replacement. Never filter on validity.
    def key(i):
        return hashlib.sha256(f"GraphES-lite-v1/{ds}/{seed}/{i}".encode()).digest()

    return sorted(sorted(range(total), key=key)[:n])


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("check", "summary", *SUBSETS))
    p.add_argument("--datasets", nargs="+", choices=DATASETS)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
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
    p.add_argument("--subset-size", dest="num_samples", type=int, default=1024)
    p.add_argument("--parent-count", type=int, default=10000, help="Size of the saved full generation")
    p.add_argument(
        "--chunk-size", type=int, default=32, help="Number of complete molecules per resume checkpoint"
    )
    p.add_argument("--device", default="cuda:0", help="FCD device; swaps run on CPU")
    p.add_argument("--reference-split", choices=("val", "test"), default="test")
    p.add_argument("--study-tag", default="molecular_lite_v1")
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
    a.datasets = a.datasets or (
        ["zinc"] if a.group in ("weights", "temperature", "non-worsening") else list(DATASETS)
    )
    if a.group in ("weights", "temperature", "non-worsening") and "qm9" in a.datasets:
        p.error("This sensitivity group is defined for ZINC only")
    if (
        len(set(a.datasets)) != len(a.datasets)
        or len(set(a.seeds or [])) != len(a.seeds or [])
        or not set(a.seeds or []) <= set(range(41, 46))
    ):
        p.error("Use unique dataset names and unique configured seeds 41–45")
    if (
        a.chunk_size < 1
        or not 2 <= a.num_samples <= a.parent_count
        or not re.fullmatch("[a-zA-Z0-9_-]+", a.study_tag)
    ):
        p.error("Invalid study tag or sample/chunk count")
    for k in ("report_root", "dataset_root", "output_root"):
        setattr(a, k, getattr(a, k).expanduser().resolve())
    a.reference_run_template = "seed_{seed}_{dataset}_grapher_final_{profile}_g345_v2"
    a.generation_tag = "paper_ablation_v1"
    return a


def folder(a, ds):
    return a.report_root / a.study_tag / ds / f"parent_{a.parent_count}_subset_{a.num_samples}"


def checked_parent(a, ds, seed):
    a = SimpleNamespace(**dict(vars(a), num_samples=a.parent_count))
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
    modules = ["scripts/run_molecular_lite.py", "scripts/check_grapher_ablation_artifacts.py"]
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
                            loaded.graphs[parent.indices[i]],
                            seed=parent.seed,
                            index=parent.indices[i],
                            config=spec["options"],
                            topology_prediction=loaded.top[parent.indices[i]],
                            attribute_prediction=loaded.typed[parent.indices[i]],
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
        from grapher.utils.networkx_pickle import load_trusted_networkx_pickle
        from grapher.models.grapher.matched_ablation import _population

        all_rows = diagnostic_rows(parent.full, tag)
        rows = [all_rows[i] for i in parent.indices]
        key = "pre_refinement_graphs" if tag == "T" else "base_graphs"
        all_graphs = _population(load_trusted_networkx_pickle(parent.paths[key]), parent.full.ids, tag)
        graphs = [all_graphs[i] for i in parent.indices]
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


@lru_cache(maxsize=1)
def reference_inputs(root, ds, split, train_hash, ref_hash, cache):
    import evaluate_generated_molecules as ev
    import rdkit

    cache.mkdir(exist_ok=True, parents=True)
    key = digest([train_hash, rdkit.__version__, sha256(Path(ev.__file__))])
    path = cache / f"training_smiles_{key}.json"
    if path.exists():
        record = read_json(path)
        train = record["smiles"]
        require(record["digest"] == digest(train), "Corrupt training SMILES cache")
    else:
        print(f"Converting the full {ds} training set once for novelty", flush=True)
        _, train, _ = ev._load_reference_graphs_and_smiles(
            dataset_root=root, dataset_name=ds, split="train"
        )
        train = sorted(set(train))
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            staged = Path(tmp) / path.name
            write_json(staged, dict(smiles=train, digest=digest(train)))
            os.replace(staged, path)
    ref, smiles, _ = ev._load_reference_graphs_and_smiles(
        dataset_root=root, dataset_name=ds, split=split
    )
    require(train and ref and smiles, "Empty reference split")
    return ref, smiles, set(train)


def evaluate(a, ds, seed, branch, meta, *, cached_only=False):
    folder = branch / f"evaluation_{a.reference_split}"
    receipt = folder / "lite_metrics.json"
    hashes = meta["shared_context"]["dataset_split_sha256"]
    proto = dict(
        hash_seed=os.getenv("PYTHONHASHSEED"),
        split=a.reference_split,
        train=hashes["train"],
        reference=hashes[a.reference_split],
        source="raw_valid",
        nspdk="eden_complexity4_hogdiff",
        subset=a.num_samples,
        code=code_hashes(
            [
                "scripts/evaluate_generated_molecules.py",
                "src/grapher/rewiring_mlp/evaluation/molecular_nspdk.py",
                "src/grapher/rewiring_mlp/molecular/graph_io.py",
            ]
        ),
    )
    settings = dict(
        signature=meta["study_signature"], graphs=meta["base_graphs"]["sha256"], protocol=proto
    )
    if receipt.exists():
        data = read_json(receipt)
        checksum = data.pop("checksum")
        require(
            digest(data) == checksum and data["settings"] == settings,
            "Stale or changed scores at " + str(branch),
        )
        print("Reusing", receipt, flush=True)
    else:
        require(not cached_only, "Missing evaluation at " + str(branch))
        import evaluate_generated_molecules as ev
        from grapher.utils.networkx_pickle import load_trusted_networkx_pickle

        cache = a.report_root / a.study_tag / ds / "metric_cache"
        reference, ref_smiles, train = reference_inputs(
            a.dataset_root,
            paper.SERIALIZED[ds],
            a.reference_split,
            hashes["train"],
            hashes[a.reference_split],
            cache,
        )
        print(f"Scoring {ds} seed {seed} {branch.name} on {a.num_samples} requests", flush=True)
        graphs = load_trusted_networkx_pickle(branch / "base_graphs.pkl")
        require(len(graphs) == a.num_samples, "Incomplete branch")
        info = ev._validity_and_smiles(graphs)
        smiles = info["valid_smiles"]
        valid = ev._select_valid_graphs(graphs, info["all_smiles"])
        require(len(valid) == len(smiles) and len(valid) > 1, "Too few raw valid molecules for FCD")
        unique = info["unique_valid_smiles"]
        novelty, novel = ev._novelty(unique, train)
        nspdk = ev.eden_nspdk_mmd(
            reference, valid, complexity=4, cache_dir=str(cache), bond_label_mode="hogdiff"
        )
        fcd, backend = ev.compute_fcd(ref_smiles, smiles, device=a.device, cache_dir=str(cache))
        require(fcd is not None, f"FCD unavailable: {backend}")
        metrics = dict(
            validity_rate=len(valid) / len(graphs),
            uniqueness_rate=len(unique) / len(valid),
            novelty_rate=novelty,
            fcd=float(fcd),
            nspdk_mmd=float(nspdk),
        )
        counts = dict(
            evaluated_count=len(graphs),
            valid_count=len(valid),
            invalid_count=len(graphs) - len(valid),
            unique_count=len(unique),
            novel_count=novel,
        )
        data = dict(settings=settings, metrics=metrics, counts=counts, fcd_backend=backend["backend"])
        require(all(math.isfinite(metrics[k]) for k in KEYS), "Nonfinite metrics")
        require(
            sha256(branch / "base_graphs.pkl") == settings["graphs"], "Graphs changed during evaluation"
        )
        write_json(receipt, dict(data, checksum=digest(data)))
    return data["metrics"], data["counts"], digest([proto, data["fcd_backend"]])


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
    chosen = indices(ds, seed, a.num_samples, a.parent_count)
    require(ctx["subset_indices"] == chosen and ctx["num_samples"] == a.parent_count, "Changed subset")
    return verify_saved(out, spec, [f"{seed}:{i}" for i in chosen])


def run_seed(a, ds, seed, arms, records, swaps, protocols):
    offline = a.task == "summary" or a.phase == "evaluate"
    parent = None if offline else checked_parent(a, ds, seed)
    loaded = None
    if a.task == "check":
        diagnostic_rows(parent, "TR")
        load_replay(parent)
        print(f"Verified {ds} seed {seed}, {a.parent_count} matched molecules", flush=True)
        return
    if parent is not None:
        chosen = indices(ds, seed, a.num_samples, a.parent_count)
        parent = SimpleNamespace(
            **dict(
                vars(parent),
                full=parent,
                indices=chosen,
                ids=[parent.ids[i] for i in chosen],
                common=dict(parent.common, subset_indices=chosen),
            )
        )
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
                        loaded = load_replay(parent.full)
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
    override = a.seeds
    for ds in a.datasets:
        a.seeds = override or DEFAULT_SEEDS[ds]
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
                            else "subset archive" if k in BASE else "replay"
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
    # EDeN uses Python hashing. Set it before interpreter startup for repeatable features.
    if os.getenv("PYTHONHASHSEED") != "0":
        os.execve(
            sys.executable,
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
            dict(os.environ, PYTHONHASHSEED="0"),
        )
    try:
        main()
    except (ValueError, OSError, check.Absent, RuntimeError, KeyError) as exc:
        raise SystemExit(f"Molecular sweep stopped: {exc}") from exc

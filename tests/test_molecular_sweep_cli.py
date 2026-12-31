"""Integration fixtures use the native molecular archive, replay kernel and checker."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import pickle
import sys
import unittest
import tempfile
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import run_molecular_sweep as cli
from run_molecular_sweep import check, paper, read_json, write_json, sha256, digest
from test_molecular_sweep_kernel import frozen_inputs, molecule
from grapher.models.grapher import molecular_sweep as kernel


def flags(root):
    return [
        "--seeds",
        "41",
        "--num-samples",
        "2",
        "--output-root",
        str(root / "runs"),
        "--report-root",
        str(root / "reports"),
        "--dataset-root",
        str(root / "datasets"),
        "--chunk-size",
        "1",
        "--device",
        "cpu",
        "--execute",
    ]


def fixture(root, ds):
    """Create and seal a two-molecule paper archive without any model weights."""
    a = cli.parse(["all", *flags(root)])
    run_id, run, gen, config = paper.reference(a, ds, 41)
    cfg = check.config_options(config)
    args = SimpleNamespace(
        dataset=ds,
        serialized_dataset=paper.SERIALIZED[ds],
        dataset_root=a.dataset_root,
        run_dir=run,
        generation_dir=gen,
        config=config,
        seed=41,
        num_samples=2,
        kind="molecular",
    )
    gen.mkdir(parents=True)
    data = a.dataset_root / args.serialized_dataset
    data.mkdir(parents=True)
    g = [molecule(False), molecule(True)]
    for split in ("train", "val", "test"):
        (data / (split + ".pkl")).write_bytes(pickle.dumps(g))
    hashes = {k: sha256(data / (k + ".pkl")) for k in ("train", "val", "test")}
    inputs = [frozen_inputs(x, i) for i, x in enumerate(g)]
    sample = inputs[0]
    h, m = kernel.kernel._typed_graphlet_summary(
        g[1], sample["typed_basis"], sample["typed_summary_config"]
    )
    inputs[1]["attribute_prediction"].update(typed_graphlet_histogram=h, typed_graphlet_mass=m)

    def summary(key):
        return dict(
            graphlet_basis=sample[key + "_basis"].to_dict(),
            summary_config=asdict(sample[key + "_summary_config"]),
        )

    cp = run / "train" / "checkpoints" / "grapher.pt"
    cp.parent.mkdir(parents=True)
    torch.save(
        dict(
            vocabulary=sample["vocabulary"].to_dict(),
            topology_summary=summary("topology"),
            attribute_summary=summary("typed"),
        ),
        cp,
    )
    train = dict(
        model_id="grapher",
        run_id=run_id,
        train_seed=41,
        checkpoint=dict(path="checkpoints/grapher.pt", sha256=sha256(cp)),
        options=cfg,
        checkpoint_selection=dict(kind="final_configured_epoch", epoch=200),
        dataset=dict(
            benchmark_id=ds,
            serialized_id=args.serialized_dataset,
            split_sha256=hashes,
            fingerprint=digest({k: dict(path=k + ".pkl", sha256=v) for k, v in hashes.items()}),
        ),
    )
    write_json(run / "train" / "manifest.json", train)
    decode = cfg["attributed"]["decode"].copy()
    decode.update(node_decode_mode=decode.pop("node_mode"), edge_decode_mode=decode.pop("edge_mode"))
    manifest = dict(
        model_id="grapher",
        run_id=run_id,
        generation_id=gen.name,
        generation_seed=41,
        num_requested=2,
        num_generated=2,
        variant=cfg["variant"],
        checkpoint=train["checkpoint"],
        sampling=dict(
            spectral_operator="combinatorial_laplacian",
            threshold=cfg["sample"]["threshold"],
            generation_batch_size=cfg["generation_batch_size"],
            separate_attribute_rng=True,
            attribute_diffusion_steps=cfg["attribute_diffusion"]["steps"],
            attribute_sampling_steps=cfg["attribute_diffusion"]["sample_steps"],
            attributed_diversification=cfg["attributed_diversification"],
            **decode,
        ),
    )
    for k, v in {
        "pre_refinement_graphs": g,
        "base_graphs": g,
        "sampled_basis_indices": [0, 1],
        cli.PRED[0]: [x["topology_prediction"] for x in inputs],
        cli.PRED[1]: [x["attribute_prediction"] for x in inputs],
    }.items():
        path = gen / (k + ".pkl")
        path.write_bytes(pickle.dumps(v))
        manifest[k] = dict(path=path.name, sha256=sha256(path))
    diag = gen / "diagnostics.json"
    write_json(
        diag,
        dict(
            per_graph=[
                dict(graph_index=i, requested_steps=2, accepted_steps=0, changed=False) for i in range(2)
            ]
        ),
    )
    manifest[cli.DIAG] = dict(path=diag.name, sha256=sha256(diag))
    write_json(gen / "manifest.json", manifest)
    _, ctx = check.invocation_context(args, cfg)
    write_json(
        gen.parent / (gen.name + ".ablation_generation_intent.json"),
        dict(context=ctx, config_file_sha256=sha256(config)),
    )
    check.seal_generation(args, cfg)
    return cli.folder(a, ds) / "seed_41"


def synthetic_scores(a, ds, seed, branch, variant):
    """Stub the expensive external FCD subprocess only in the automated suite."""
    folder = branch / "evaluation_test"
    row = dict(
        num_generated_graphs=2,
        num_valid_generated_molecules=2,
        num_invalid_generated_molecules=0,
        unique_valid_count=2,
        novel_unique_valid_count=0,
        fcd_num_valid_generated_molecules=2,
        validity_without_correction=1.0,
        uniqueness_rate=1.0,
        novelty_rate=0.0,
        fcd=1.0 if variant == "T" else 2.0,
        nspdk_mmd=0.08,
        graphlet_histogram_mmd=0.2,
        graphlet_selected_mass_mmd=0.1,
    )
    protocol = dict(
        strict_raw_metrics=True,
        validity_denominator_complete=True,
        metric_molecule_source="raw_valid",
        metric_population_count=2,
        fcd=dict(generated_smiles_source="raw_valid", backend="synthetic"),
        nspdk=dict(
            backend="hogdiff_eden_neighborhood_pair_linear_mmd", complexity=4, bond_label_mode="hogdiff"
        ),
    )
    write_json(folder / cli.REPORTS[0], dict(metrics=row, protocol=protocol))
    write_json(folder / cli.REPORTS[1], dict(metrics=dict(qed_mean=0.2)))
    write_json(folder / cli.REPORTS[2], dict(status="complete"))


class TestMolecularCommands(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.args = flags(self.root)

    def test_subset_union_matches_two_dataset_plan(self):
        for ds, count in (("zinc", 15), ("qm9", 10)):
            full = set(cli.select(ds, "all"))
            groups = ["reference", "budgets", "weights", "temperature"]
            if ds == "zinc":
                groups.append("non-worsening")
            self.assertEqual(full, set.union(*(set(cli.select(ds, x)) for x in groups)))
            self.assertEqual(len(full), count)
        cli.main(["all", "--report-root", str(self.root)])
        self.assertFalse(list(self.root.iterdir()))

    def test_archive_to_summary_then_offline_reuse(self):
        import csv

        folders = {ds: fixture(self.root, ds) for ds in cli.DATASETS}
        original = {p: sha256(p) for p in (self.root / "runs").rglob("*") if p.is_file()}
        with patch.object(paper, "evaluation", side_effect=synthetic_scores) as call:
            cli.main(["check", *self.args])
            cli.main(["all", "--phase", "replay", *self.args])
            call.assert_not_called()
            cli.main(["all", "--phase", "evaluate", *self.args])
            self.assertEqual(call.call_count, 25)
            cli.main(["weights", *self.args])
            self.assertEqual(call.call_count, 25)
            (self.root / "runs").rename(self.root / "offline")
            cli.main(["all", "--phase", "evaluate", *self.args])
            (self.root / "datasets").rename(self.root / "offline_data")
            cli.main(["summary", *self.args])
            self.assertEqual(call.call_count, 25)
        (self.root / "offline").rename(self.root / "runs")
        self.assertEqual(
            original, {p: sha256(p) for p in (self.root / "runs").rglob("*") if p.is_file()}
        )
        for ds, seed in folders.items():
            summary = seed.parent / "summaries/test/all/seeds_41"
            with (summary / "paired_contrasts.csv").open() as f:
                rows = {r["arm"]: r for r in csv.DictReader(f) if r["metric"] == "fcd"}
            self.assertEqual(float(rows["B2"]["mean"]), 1.0)
            self.assertEqual(rows["B2"]["sd"], "")
            self.assertEqual(rows["typed_only"]["minus"], "B2")
            self.assertEqual(float(rows["typed_only"]["mean"]), 0.0)
            with (summary / "accepted_swaps.csv").open() as f:
                self.assertEqual(
                    sum(int(r["n"]) for r in csv.DictReader(f)), 2 * len(cli.select(ds, "all"))
                )
        (folders["zinc"] / "B1/evaluation_test/qed/qed_metrics.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed evaluation"):
            cli.main(["summary", *self.args])

    def test_interrupt_and_resume_preserve_ids(self):
        folder = fixture(self.root, "zinc")
        args = ["budgets", "--datasets", "zinc", "--phase", "replay", *self.args]
        replay = kernel.replay_one

        def stop(*args, **kw):
            if kw["index"] == 1:
                raise ValueError("interrupt")
            return replay(*args, **kw)

        with patch.object(kernel, "replay_one", side_effect=stop):
            with self.assertRaisesRegex(RuntimeError, "stopped at sample 41:1"):
                cli.main(args)
        self.assertFalse((folder / "B1").exists())
        with patch.object(kernel, "replay_one", wraps=replay) as call:
            cli.main(args)
            self.assertEqual(call.call_count, 7)
            self.assertEqual(call.call_args_list[0].kwargs["index"], 1)
        self.assertFalse((folder / ".B1.work").exists())
        self.assertEqual(read_json(folder / "B1/manifest.json")["sample_ids"], ["41:0", "41:1"])
        (folder / "B1/base_graphs.pkl").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            cli.main(args)

    def test_preflight_rejects_malformed_prediction(self):
        fixture(self.root, "qm9")
        a = cli.parse(["check", *self.args])
        parent = cli.checked_parent(a, "qm9", 41)
        path = parent.paths[cli.PRED[0]]
        rows = pickle.loads(path.read_bytes())
        del rows[0]["orbit_mean_counts"]
        path.write_bytes(pickle.dumps(rows))
        with self.assertRaisesRegex(ValueError, "orbit_mean_counts"):
            cli.load_replay(parent)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            cli.checked_parent(a, "qm9", 41)


if __name__ == "__main__":
    unittest.main()

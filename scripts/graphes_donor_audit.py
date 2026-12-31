#!/usr/bin/env python3
"""GraphES paper donor analysis. Run at repo root, on trusted project pickles only.
Reads managed generations, no training or generation. Use --reference-only to
skip sensitivity runs. Optional basis branches are discovered independently.
All rates are fractions. "indexed" compares edges in the stored node order.
d_str is the paper's three-round structural pseudodistance. Exact equality of
unlabelled graphs uses NetworkX isomorphism. Each seed is a replicate.
"""
from __future__ import annotations
import argparse
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path
import networkx as nx

def check(ok, message):
    if not ok:
        raise ValueError(message)

def artifact(folder, manifest, key):
    rec = manifest[key]
    path = folder / rec["path"]
    check(path.resolve().parent == folder.resolve(), f"Unexpected artifact path {path}")
    check(sha256(path) == rec["sha256"], f"Changed artifact {path}")
    return path

def graph_key(g):
    check(isinstance(g,nx.Graph) and not g.is_directed() and not g.is_multigraph()
          and not nx.number_of_selfloops(g) and set(g) == set(range(len(g))),
          "Expected a simple graph in indexed donor order 0..n-1")
    return len(g), frozenset((min(i,j), max(i,j)) for i,j in g.edges())

class Classes:
    """Cache labelled graphs, confirm equivalence within each degree bucket by VF2."""
    def __init__(self):
        self.index = {}
        self.buckets = defaultdict(list)
        self.profiles = []
    def get(self, g):
        k = graph_key(g)
        if k not in self.index:
            sig = tuple(sorted(d for _,d in g.degree()))
            for candidate, c in self.buckets[sig]:
                if nx.is_isomorphic(g, candidate):
                    break
            else:
                c = len(self.profiles)
                self.profiles.append(structural_profile(g, 3))
                self.buckets[sig].append((g,c))
            self.index[k] = c
        return self.index[k]
    def distance(self,i,j):
        return 0.0 if i == j else structural_distance(self.profiles[i],self.profiles[j])

def avg(rows,k):
    vals = [r[k] for r in rows if r.get(k) is not None]
    return st.fmean(vals) if vals else None

def summarize(rows, prefix, seed_rows, donor_rows):
    group = defaultdict(list)
    for r in rows:
        group[r["donor"]].append(r)
    repeated = []
    for donor, obs in sorted(group.items()):
        counts = Counter(r["class_id"] for r in obs)
        n = len(obs)
        discord = (1 - sum(v*(v-1) for v in counts.values())/(n*(n-1))) if n>1 else None
        if n>1:
            repeated.append(discord)
        donor_rows.append(dict(prefix,donor=donor,nodes=obs[0]["nodes"],draws=n,
            distinct_isomorphism_classes=len(counts),fraction_isomorphic_to_donor=avg(obs,"donor_iso"),
            mean_d_str=avg(obs,"donor_d_str"),pair_nonisomorphism=discord))
    out = dict(prefix, count=len(rows),donors=len(group),donors_with_repeats=len(repeated),
               mean_within_donor_pair_nonisomorphism=st.fmean(repeated) if repeated else None,
               uniqueness=len(set(r["class_id"] for r in rows))/len(rows))
    for k in ("donor_iso","indexed_equal","indexed_edge_jaccard","donor_d_str","novel_vs_train","matches_other_train_only",
              "donor_changed","donor_class_changed","noniso_vs_anchor","d_str_vs_anchor",
              "eligible","rotated","operator_relative_change"):
        out[k] = avg(rows,k)
    for k in ("donor_changed","donor_class_changed","rotated"):
        changed = [r for r in rows if r[k]]
        out["n_"+k] = len(changed) if out[k] is not None else None
        out["noniso_vs_anchor_given_"+k] = avg(changed,"noniso_vs_anchor")
        out["d_str_vs_anchor_given_"+k] = avg(changed,"d_str_vs_anchor")
    rotated = [r for r in rows if r["rotated"]]
    out["rotated_donors"] = len({r["donor"] for r in rotated}) if out["rotated"] is not None else None
    out["mean_operator_change_given_rotated"] = avg(rotated,"operator_relative_change")
    seed_rows.append(out)

def audit(args, ds, seed, seed_rows, donor_rows, inputs, missing):
    n = args.num_samples
    ids = [f"{seed}:{i}" for i in range(n)]
    run = args.root/"outputs/baselines/grapher"/ds/f"seed_{seed}_{ds}_grapher_final_tau0p4_B1to4_g345_v2"
    gen = run/"generations"/f"paper_ablation_v1_seed_{seed}_n_{n}"
    def meta(folder):
        p = folder/"manifest.json"
        m = read_json(p)
        check(m["generation_seed"]==seed, f"Wrong seed in {p}")
        inputs[str(p)] = sha256(p)
        return m
    parent = meta(gen)
    cp = parent["checkpoint"]["sha256"]
    check(parent["num_generated"]==n and parent["run_id"]==run.name,"Wrong parent run or count")
    orig = load(artifact(gen,parent,"sampled_basis_indices"))
    check(len(orig)==n, "Incomplete donor list")
    trainpath = args.root/"outputs/datasets"/("sbm" if ds=="community_small" else ds)/"train.pkl"
    split_hash = sha256(trainpath)
    inputs[str(trainpath)] = split_hash
    refs = {}
    for tag in ("T","TR"):
        folder = gen/"ablations"/tag
        m = meta(folder)
        prov = m["provenance"]
        check(m["sample_ids"]==ids and not m.get("failures") and m["completed_count"]==n
              and prov["dataset_split_sha256"]["train"]==split_hash and prov["dataset"]==ds
              and prov["checkpoint_sha256"]==cp and prov["source_generation_manifest_sha256"]==inputs[str(gen/"manifest.json")],
              f"Reference provenance, IDs or training split differ at {folder}")
        refs[tag] = load(artifact(folder,m,"base_graphs"))
    bank = [nx.convert_node_labels_to_integers(g,ordering="sorted") for g in load(trainpath)]
    check(all(0<=d<len(bank) for d in orig), "Bad donor index")
    eq = Classes()
    train_classes = [eq.get(g) for g in bank]
    train_set = set(train_classes)
    sizes = [len(bank[d]) for d in orig]
    sample_rows = []
    def process(tag, graphs, inds, anchor_name=None, anchor=None, diag=None):
        check(len(graphs)==len(inds)==n and (diag is None or len(diag)==n),f"Incomplete {tag}")
        records = []
        common = dict(dataset=ds,seed=seed,variant=tag,anchor=anchor_name)
        for i,(g,d) in enumerate(zip(graphs,inds)):
            check(0<=d<len(bank) and len(g)==len(bank[d])==sizes[i],f"Size/index mismatch {tag} {i}")
            check(g.graph.get("sample_id") in (None,ids[i]) or tag=="Replay",f"ID mismatch {tag} {i}")
            cid = eq.get(g)
            donor_class = train_classes[d]
            oe = graph_key(g)[1]
            de = graph_key(bank[d])[1]
            target = anchor[i] if anchor is not None else None
            b = diag[i] if diag is not None else {}
            check(b.get("graph_index",i)==i and b.get("basis_index",d)==d,"Basis diagnostic ID mismatch")
            r = dict(common,sample_id=ids[i],nodes=len(g),donor=d,class_id=cid,
                     donor_iso=int(cid==donor_class),indexed_equal=int(oe==de),
                     indexed_edge_jaccard=len(oe & de)/len(oe | de) if oe or de else 1.,
                     donor_d_str=eq.distance(cid,donor_class),novel_vs_train=int(cid not in train_set),
                     matches_other_train_only=int(cid!=donor_class and cid in train_set),
                     donor_changed=int(d!=orig[i]),donor_class_changed=int(donor_class!=train_classes[orig[i]]),
                     noniso_vs_anchor=int(cid!=target) if target is not None else None,
                     d_str_vs_anchor=eq.distance(cid,target) if target is not None else None,
                     eligible=int(b["repeated_pairs_available"]>0) if tag=="B_repeated" else None,
                     rotated=int(b["applied_rotations"]>0) if tag in ("B_repeated","B_random_rotation") else None,
                     operator_relative_change=b.get("donor_operator_relative_change"))
            records.append(r)
        sample_rows.extend(records)
        summarize(records,common,seed_rows,donor_rows)
        print(ds,seed,tag,"own donor isomorphism",round(avg(records,"donor_iso"),6),flush=True)
        return [r["class_id"] for r in records]
    replay = process("Replay",[bank[d] for d in orig],orig)
    t = process("T",refs["T"],orig,"Replay",replay)
    process("TR",refs["TR"],orig,"T",t)
    if not args.reference_only:
        for control in ("donor_random","donor_guided"):
            f = args.root/"outputs/ablations/grapher_missing"/args.study_tag/ds/control/f"seed_{seed}_n_{n}"/("B_"+control)
            if not (f/"manifest.json").exists():
                missing.append(dict(dataset=ds,seed=seed,variant=control))
                continue
            cm = meta(f)
            check(cm["sample_ids"]==ids and cm["shared_context"]["source_generation_manifest_sha256"]==inputs[str(gen/"manifest.json")],f"Unmatched {control}")
            process(control,load(artifact(f,cm,"base_graphs")),orig,"Replay",replay)
        baseline = None
        for tag in ("B_original","B_haar","B_donor_1","B_donor_2","B_sign","B_repeated","B_random_rotation",
                    "B_reservoir_1","B_reservoir_4","B_reservoir_16","B_reservoir_all"):
            paths = sorted(p for p in gen.parent.glob("sampling_*_"+tag) if (p/"manifest.json").is_file())
            if not paths:
                missing.append(dict(dataset=ds,seed=seed,variant=tag))
                continue
            check(len(paths)==1, f"Ambiguous {tag} runs {paths}. Select a single managed archive before analysis.")
            folder = paths[0]
            m = meta(folder)
            check(m["num_generated"]==n and m["run_id"]==run.name and m["checkpoint"]["sha256"]==cp
                  and m.get("generation_batch_size")==parent.get("generation_batch_size"),
                  f"Checkpoint, run or count differs in {folder}")
            inds = load(artifact(folder,m,"sampled_basis_indices"))
            cfg = m["effective_sample_config"]
            sched = cfg["basis_ablation"]
            check(sched["indices"]==inds and sched["expected_node_counts"]==sizes,
                  f"Applied schedule differs in {folder}")
            check(not cfg.get("degree_constrained_realization",{}).get("enabled",False), "Expected T decoder")
            if tag in ("B_original","B_haar","B_sign","B_repeated","B_random_rotation"):
                check(inds==orig, f"Orientation control changed donor IDs in {folder}")
            if tag=="B_reservoir_1":
                check(len(set(inds))==len(set(sizes)), "Reservoir has more than one donor per size")
            diag = None
            if tag in ("B_sign","B_repeated","B_random_rotation"):
                diag = read_json(artifact(folder,m,"eigenbasis_perturbation_diagnostics"))["per_graph"]
            graphs = load(artifact(folder,m,"base_graphs"))
            if tag=="B_original":
                baseline = process(tag,graphs,inds,"T",t)
            else:
                process(tag,graphs,inds,"B_original" if baseline is not None else None,baseline,diag)
    write_csv(args.out/ds/f"seed_{seed}_graphs.csv",sample_rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--datasets",nargs="+",choices=("community_small","ego_small"),default=["community_small","ego_small"])
    p.add_argument("--seeds",nargs="+",type=int,default=list(range(41,46)))
    p.add_argument("--num-samples",type=int,default=1024)
    p.add_argument("--study-tag",default="donors_v1")
    p.add_argument("--reference-only",action="store_true")
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    a.root = a.root.resolve()
    check(len(set(a.seeds))==len(a.seeds) and len(set(a.datasets))==len(a.datasets) and a.num_samples>0,"Invalid repeat/count")
    global load, read_json, write_csv, structural_profile, structural_distance, sha256
    sys.path[:0] = [str(a.root/"scripts"),str(a.root/"src")]
    from grapher.utils.networkx_pickle import load_trusted_networkx_pickle as load
    from analyze_grapher_paper_experiments import read_json, write_csv, structural_profile, structural_distance, sha256
    if not a.out:
        from datetime import datetime
        a.out = a.root/"outputs/ablations/donor_audit"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    a.out.mkdir(exist_ok=False,parents=True)
    print("Writing audit to",a.out,flush=True)
    inputs,missing,seed_rows,donor_rows = {},[],[],[]
    for ds in a.datasets:
        for seed in a.seeds:
            audit(a,ds,seed,seed_rows,donor_rows,inputs,missing)
    write_csv(a.out/"per_seed.csv",seed_rows)
    write_csv(a.out/"per_donor.csv",donor_rows)
    summaries = []
    for ds,tag,anchor in sorted(set((r["dataset"],r["variant"],r["anchor"] or "") for r in seed_rows)):
        cells = [r for r in seed_rows if r["dataset"]==ds and r["variant"]==tag and (r["anchor"] or "")==anchor]
        for k in cells[0]:
            if k in ("dataset","variant","anchor","seed"):
                continue
            vals = [r[k] for r in cells if r[k] is not None]
            if vals:
                summaries.append(dict(dataset=ds,variant=tag,anchor=anchor,metric=k,replicates=len(vals),
                    requested_seeds=len(a.seeds),mean=st.fmean(vals),sd=st.stdev(vals) if len(vals)>1 else None))
    write_csv(a.out/"summary.csv",summaries)
    (a.out/"audit.json").write_text(json.dumps(dict(input_hashes=inputs,missing_optional_runs=missing,
        reference_only=a.reference_only,seeds=a.seeds,datasets=a.datasets,
        note="Unweighted seed means. Within a seed, pair nonisomorphism averages equally over donors with at least two draws. Null if none. Rotation and donor changes use conditional denominators. Class IDs are local to a dataset and seed."),indent=2))
    if missing:
        print("Missing optional branches:",len(missing),"See audit.json. Check replicate counts before reporting.")
    print("Completed",a.out)
if __name__=="__main__":
    main()

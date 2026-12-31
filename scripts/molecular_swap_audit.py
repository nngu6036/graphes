#!/usr/bin/env python3
"""Describe the original GraphES molecular T+R traces without loading graph pickles.
Run from the repository root. Only the new output directory is written.
A zero requested count on a skipped source is not a fixed-budget experiment.
All rates are fractions. Indexed changes need not change molecular identity.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import fmean, stdev


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()


def table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def numbers(values):
    return [x for x in values if type(x) in (int, float) and math.isfinite(x)]


def avg(values):
    x = numbers(values)
    return fmean(x) if x else None


def summarize(rows):
    n = len(rows)
    a = [r["accepted_steps"] for r in rows]
    b = [r["requested_steps"] for r in rows]
    energy = numbers(r["energy_change"] for r in rows)
    edited = [r for r in rows if r["accepted_steps"] > 0]
    ne = sum(r["accepted_steps"] for r in rows)
    steps = sum(r["candidate_counts_measured"] for r in rows)
    worsened = sum(r["worsening_moves"] for r in rows)
    observed = sum(r["moves_with_energy"] for r in rows)
    result = dict(n=n, requested_total=sum(b), accepted_total=ne, mean_requested=fmean(b),
                  mean_accepted=fmean(a), fraction_zero_accepted=a.count(0)/n,
                  fraction_requested_slots_filled=ne/sum(b) if sum(b) else None,
                  fraction_indexed_graph_changed=avg(r["changed"] for r in rows),
                  n_energy=len(energy), mean_energy_change=avg(energy),
                  mean_energy_change_among_edited=avg(r["energy_change"] for r in edited),
                  moves_with_energy=observed,
                  fraction_moves_increasing_energy=worsened/observed if observed else None,
                  moves_with_candidate_counts=steps,
                  fraction_single_candidate=sum(r["single_candidate"] for r in rows)/steps if steps else None)
    for name in DRIFT:
        result["mean_"+name] = avg(r.get(name) for r in rows)
    return result


DRIFT = ("laplacian_spectrum_rmse","normalized_edge_symmetric_difference",
         "graphlet_mean_histogram_tv","orbit_histogram_tv","clustering_histogram_tv")


def audit(args, dataset, seed):
    n = args.num_samples
    run = f"seed_{seed}_{dataset}_grapher_final_B1to4_g345_v2"
    parent = args.root/"outputs/baselines/grapher"/dataset/run/"generations"/f"paper_ablation_v1_seed_{seed}_n_{n}"
    m = read(parent/"manifest.json")
    check(m["generation_seed"] == seed and m["run_id"] == run and
          m["num_generated"] == n and m["num_requested"] == n, f"Wrong generation in {parent}")
    rec = m["attributed_diversification_diagnostics"]
    file = parent/rec["path"]
    check(file.resolve().parent == parent.resolve(), "Unexpected diagnostics path")
    digest = sha(file)
    check(digest == rec["sha256"], f"Diagnostic hash mismatch in {file}")
    data = read(file)
    src = data["per_graph"]
    check(len(src) == n, f"Incomplete {file}")
    info = dict(dataset=dataset,seed=seed,file=str(file),sha256=digest,config=data.get("config"))
    paired = {}
    if args.with_drift:
        report = args.root/"outputs/ablations/grapher_missing/drift"/dataset/f"seed_{seed}_n_{n}"/"T_to_TR"/"rewiring_drift_report.json"
        d = read(report)
        check((d.get("diagnostic_source") or {}).get("sha256")==digest, f"Wrong drift diagnostics in {report}")
        paired = {r["sample_id"]:r for r in d["per_sample"]}
        check(len(paired)==len(d["per_sample"])==n, f"Unpaired drift in {report}")
        info.update(drift_path=str(report), drift_sha256=sha(report))
    rows = []
    for i,r in enumerate(src):
        sid = f"{seed}:{i}"
        check(r.get("graph_index")==i and r.get("sample_id",sid)==sid, f"Misaligned diagnostics at {sid}")
        b,a = r["requested_steps"],r["accepted_steps"]
        check(type(b) is int and type(a) is int and 0<=a<=b<=4, f"Unexpected swap counts at {sid}")
        trace = r.get("trace")
        if trace is not None:
            check(isinstance(trace,list) and len(trace)==a, f"Trace length mismatch at {sid}")
        trace = trace or []
        choices = numbers(t.get("candidates_inside_trust_region") for t in trace)
        energies = [(t["energy_before"],t["energy_after"]) for t in trace
                    if len(numbers([t.get("energy_before"),t.get("energy_after")]))==2]
        pair = numbers([r.get("initial_energy"),r.get("final_energy")])
        row = dict(dataset=dataset,seed=seed,sample_id=sid,requested_steps=b,accepted_steps=a,
                   stop_reason=r.get("stop_reason") or "unrecorded",
                   changed=int(r["changed"]) if type(r.get("changed")) is bool else None,
                   candidate_counts_measured=len(choices),single_candidate=choices.count(1),
                   moves_with_energy=len(energies),worsening_moves=sum(y>x+1e-12 for x,y in energies),
                   energy_change=pair[1]-pair[0] if len(pair)==2 else None)
        if args.with_drift:
            other = paired[sid]
            check(other["rewiring"]["accepted_steps"]==a and other["rewiring"]["requested_steps"]==b,
                  f"Unmatched counts for {sid}")
            row.update({key:other["metrics"][key] for key in DRIFT})
        rows.append(row)
    return rows,info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--datasets",nargs="+",choices=["zinc","qm9"],default=["zinc","qm9"])
    p.add_argument("--seeds",nargs="+",type=int,default=list(range(41,46)))
    p.add_argument("--num-samples",type=int,default=10000)
    p.add_argument("--with-drift",action="store_true",help="Join verified output of paper_missing.sh drift")
    p.add_argument("--out",type=Path,help="New output directory")
    args = p.parse_args()
    check(args.num_samples>0 and len(set(args.seeds))==len(args.seeds) and
          len(set(args.datasets))==len(args.datasets),"Invalid count or duplicate seed/dataset")
    out = args.out or args.root/"outputs/ablations/molecular_swap_audit"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    summaries,grid,stops,sources,means = [],[],[],[],[]
    for dataset in args.datasets:
        for seed in args.seeds:
            rows,info = audit(args,dataset,seed)
            sources.append(info)
            meta = dict(dataset=dataset,seed=seed)
            table(out/f"{dataset}_{seed}.csv",rows)
            grouped = defaultdict(list)
            for r in rows:
                b,a = r["requested_steps"],r["accepted_steps"]
                for key in [("all","all"),(b,"all"),("all",a),(b,a)]:
                    grouped[key].append(r)
            for (b,a),subset in grouped.items():
                summaries.append(dict(meta,requested=b,accepted=a,**summarize(subset)))
            for b in range(5):
                total = len(grouped[b,"all"])
                for a in range(b+1):
                    size = len(grouped[b,a])
                    grid.append(dict(meta,requested=b,accepted=a,n=size,requested_group_n=total,
                                     fraction_within_requested=size/total if total else None))
            for key,num in Counter((r["requested_steps"],r["accepted_steps"],r["stop_reason"]) for r in rows).items():
                stops.append(dict(meta,requested=key[0],accepted=key[1],reason=key[2],n=num))
            print(dataset,seed,"mean accepted",round(fmean(r["accepted_steps"] for r in rows),4),flush=True)
    cells = defaultdict(list)
    for s in summaries:
        for k,v in s.items():
            if k not in ("dataset","seed","requested","accepted"):
                cells[s["dataset"],s["requested"],s["accepted"],k].append(v)
    for (dataset,b,a,k),v in cells.items():
        vals = numbers(v)
        if vals:
            means.append(dict(dataset=dataset,requested=b,accepted=a,metric=k,seeds_measured=len(vals),
                              seeds_requested=len(args.seeds),mean=fmean(vals),sample_sd=stdev(vals) if len(vals)>1 else None))
    table(out/"per_seed.csv",summaries)
    table(out/"requested_by_accepted.csv",grid)
    table(out/"stop_reasons.csv",stops)
    table(out/"mean_sd.csv",means)
    (out/"inputs.json").write_text(json.dumps(dict(sources=sources,notes=[
        "Descriptive strata from archived variable-budget T+R. Zero requests can be skipped sources.",
        "Missing measurements are excluded. Empty cells are shown in requested_by_accepted.csv.",
        "Energy denotes the frozen summary objective. Positive changes indicate worsening.",
        "Single-candidate and worsening fractions use recorded accepted moves. Changed means indexed graph change.",
        "Across-seed summaries use equal seed weights. Drift fields are topology only and require --with-drift."
    ]),indent=2),encoding="utf-8")
    print("Saved",out)


if __name__ == "__main__":
    main()

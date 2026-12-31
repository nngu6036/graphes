import sys, json, pickle
from types import SimpleNamespace
from pathlib import Path
from dataclasses import asdict
import networkx as nx
import torch
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from grapher.models.grapher import sampling_ablation as sampling, eigenbasis_perturbation as ep
from grapher.models.grapher.graphlet_stage3 import default_fixed_target_graphlet_refinement_options
from grapher.models.grapher.matched_ablation import _sha
from grapher.properties.summary import SummaryConfig
from grapher.rewiring_mlp.generic.basis import TopologyGraphletBasis
from grapher.rewiring_mlp.generic.graphlets import extract_topology_graphlet_target

def test_haar():
    cfg=ep.resolve_config({"eigenbasis_perturbation":dict(enabled=True,method="haar",stage="reverse",sigma=0,num_rotations=0)})
    def draw(x,seed):
        return ep.perturb_laplacian_basis(x,torch.tensor([4,7]),config=cfg,rng=np.random.default_rng(seed))
    x=torch.eye(7).repeat(2,1,1)
    q,rows=draw(x,7)
    assert torch.equal(q,draw(-x,7)[0]) and not torch.equal(q,draw(x,8)[0])
    assert torch.allclose(q.mT@q,x,atol=1e-6)
    assert torch.equal(q[0,4:],x[0,4:])
    assert all(r['haar_resampled'] and r["zero_mode_error_after"]<1e-6 for r in rows)

@pytest.mark.parametrize('mode',['donor_random','donor_guided'])
def test_replay(tmp_path,mode):
    p=tmp_path
    g=nx.cycle_graph(6)
    summary=SummaryConfig(graphlet_history=True,graphlet_backend="exact",clustering_summary=False)
    basis=TopologyGraphletBasis.from_config(summary)
    h,m=extract_topology_graphlet_target(g,graphlet_basis=basis,summary_config=summary)
    cp=p/'cp.pt'
    torch.save(dict(basis_num_nodes=[6],basis_adjacencies=[nx.to_numpy_array(g)],
        structure_summary=dict(enabled=True,graphlet_basis=basis.to_dict(),summary_config=asdict(summary))),cp)
    (p/'sbm').mkdir()
    (p/'sbm/train.pkl').write_bytes(pickle.dumps([g]))
    tr=p/'ablations/TR'
    tr.mkdir(parents=True)
    d=tr/'diagnostics.json'
    d.write_text(json.dumps(dict(per_graph=[dict(sample_id='41:0',requested_steps=2,rewiring_seed=117)])))
    (tr/'manifest.json').write_text(json.dumps(dict(diagnostics=dict(path=d.name,sha256=_sha(d)))))
    gen={}
    items=dict(sampled_basis_indices=[0])
    if mode=='donor_guided':
        items.update(predicted_structure_summaries=[dict(graph_index=0,graphlet_histogram=h,graphlet_mass=m)])
    for k,v in items.items():
        f=p/(k+'.pkl')
        f.write_bytes(pickle.dumps(v))
        gen[k]=dict(path=f.name,sha256=_sha(f))
    (p/'manifest.json').write_text(json.dumps(gen))
    a=SimpleNamespace(kind='matched',dataset_root=p,serialized_dataset='sbm',study=mode,
        generation_dir=p, output_root=p/'out',seed=41,num_samples=1,device='cpu',
        perturbation_sigma=.5,rotations=8,repeated_atol=1e-6,repeated_rtol=1e-5)
    cfg=dict(graphlet_refinement=default_fixed_target_graphlet_refinement_options())
    for _ in range(2):
        result=sampling.run_study(a,cfg,gen,dict(checkpoint_sha256=_sha(cp)),cp,[dict(name=mode,control=mode)])
        diag=json.loads((p/'out'/mode/'diagnostics.json').read_text())
        assert not result["failed_count"],diag
        r=diag["per_graph"][0]
        assert r['requested_steps']==2 and r['rewiring_seed']==117 and r['original_donor_index']==0

"""Independent coordinate, replay and command checks with no benchmark data."""
import sys
import subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import networkx as nx
import pytest
import yaml

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"),str(ROOT/"scripts")]
from grapher.models.grapher import vanilla_gsdm as v
from grapher.experiments.learning_ablation import build_control_config, COORDINATES
from grapher_novelty import shuffle_indices, random_swaps


@pytest.mark.parametrize("name", list(COORDINATES))
def test_coordinates(name):
    base = yaml.safe_load((ROOT/"configs/experiments/grapher_paper_ablation/community_small_seed_41_matched.yaml").read_text())
    opt = build_control_config(base, "community_small", name, 41)["grapher"]
    assert opt["model"] == base["grapher"]["model"]
    assert opt["structure_summary"] == base["grapher"]["structure_summary"]
    assert not opt["graphlet_refinement"]["enabled"]
    kind = opt["sde"]["spectral_parameterization"]
    x = torch.tensor([[0.,1.,1.,3.],[0.,2.,3.,0.],[0.,0.,0.,0.]])
    flags = torch.tensor([[1.,1.,1.,1.],[1.,1.,1.,0.],[1.,0.,0.,0.]])
    stats = v._fit_laplacian_log_gap_stats(x,flags,epsilon=1e-6,min_std=1e-3,kind=kind)
    args = dict(spectral_operator="combinatorial_laplacian",spectral_transform=dict(stats,kind=kind))
    z = v._operator_eigenvalues_to_spectral_state(x,flags,**args)
    assert torch.allclose(v._spectral_state_to_operator_eigenvalues(z,flags,**args), x, atol=1e-5)
    assert not z[:,0].any() and not z[flags==0].any()


def test_isotonic():
    x = torch.tensor([[3.,1.,8.,-100.],[-3.,-1.,9.,1.]])
    fit = v._ordered_projection(x,torch.tensor([[True,True,True,False],[True]*4]))
    assert fit.tolist()==[[2.,2.,8.,0.],[0.,0.,5.,5.]]


def test_shuffle():
    graphs = [nx.path_graph(n) for n in [4,5,6,5,4,4]]
    ids = shuffle_indices(graphs,41)
    assert ids == shuffle_indices(graphs,41)
    assert sorted(ids) == list(range(6))
    for i,j in enumerate(ids):
        assert len(graphs[i])==len(graphs[j])
        assert (i==j)==(i==2)


def test_uniform():
    cfg = dict(proposal_budget=32, valid_candidate_budget=8, preserve_connectivity=True, reject_revisited_states=True)
    g = nx.cycle_graph(12)
    out, r = random_swaps(g,cfg,41,4)
    assert nx.is_connected(out) and dict(out.degree()) == dict(g.degree())
    assert r["accepted_steps"]==4
    assert nx.utils.graphs_equal(out, random_swaps(g,cfg,41,4)[0])
    assert random_swaps(nx.empty_graph(4),cfg,41,4)[1]["skipped"]
    assert random_swaps(nx.complete_graph(4),cfg,41,4)[1]["accepted_steps"]==0


@pytest.mark.parametrize("arg,expected", [
    ("coordinates --coordinates direct gap log_gap --reuse-reference","--variants Direct Gap --seeds"),
    ("guidance --models S4 --policies guided","paper_learning_v1_S4"),
    ("guidance --models full --policies random shuffled","full_shuffled"),
    ("learning_diagnostics --variants full S4 Direct Gap","paper_coordinates_v1_Direct"),
    ("novelty_summary --include-s4-random","S4_guided_minus_S4_random")])
def test_previews(arg,expected,tmp_path):
    result=subprocess.check_output([sys.executable,"scripts/run_grapher_paper_experiments.py",
        *arg.split(),"--seeds","41","--report-root",str(tmp_path)],cwd=ROOT,text=True)
    assert expected in result and "qm9" not in result and not list(tmp_path.iterdir())

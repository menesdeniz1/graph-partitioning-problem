from collections import Counter
import random
import networkx as nx
import numpy as np
import pytest
from algorithm1 import graph_partitioning_heuristic, cut_size
from algorithm2 import spectral_partitioning, kmeans
from algorithm3 import genetic_algorithm, select_top_indices

def run(method, graph, k):
    random.seed(7)
    np.random.seed(7)
    if method == 'local': return graph_partitioning_heuristic(graph,k)
    if method == 'genetic': return genetic_algorithm(graph,k,population_size=10,generations=10)
    return dict(zip(graph,spectral_partitioning(graph,k)))

@pytest.mark.parametrize('method',['local','genetic','spectral'])
@pytest.mark.parametrize('graph,k',[(nx.path_graph(8),2),(nx.complete_graph(6),3),(nx.empty_graph(4),2),(nx.path_graph(1),1),(nx.path_graph(5),5),(nx.Graph([('a','b'),('b','c')]),2)])
def test_valid_reproducible_partition(method,graph,k):
    result=run(method,graph,k)
    assert set(result)==set(graph)
    assert set(result.values())==set(range(k))
    assert result==run(method,graph,k)
    assert 0 <= cut_size(graph,result) <= graph.number_of_edges()
    if method!='spectral':
        sizes=Counter(result.values()).values()
        assert max(sizes)-min(sizes)<=1

@pytest.mark.parametrize('method',['local','genetic','spectral'])
@pytest.mark.parametrize('graph,k',[(nx.Graph(),1),(nx.path_graph(3),0),(nx.path_graph(3),4),(nx.path_graph(3),True),(nx.path_graph(3),1.5),(nx.DiGraph([(0,1)]),1)])
def test_invalid_input(method,graph,k):
    with pytest.raises(ValueError): run(method,graph,k)

def test_identical_rows_no_nan_or_empty_cluster():
    centers,labels=kmeans(np.ones((6,2)),3)
    assert np.isfinite(centers).all()
    assert len(set(labels))==3

def test_selection_fraction():
    assert set(select_top_indices(list(range(50)),0.2))==set(range(40,50))

def test_known_cut():
    assert cut_size(nx.path_graph(4),{0:0,1:0,2:1,3:1})==1

def test_local_keeps_best():
    graph=nx.path_graph(10)
    assert cut_size(graph,run('local',graph,2)) <= cut_size(graph,{v:i%2 for i,v in enumerate(graph)})

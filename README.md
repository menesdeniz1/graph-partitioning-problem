# Graph partitioning experiments

University coursework exploring unweighted cut minimization on simple undirected graphs. These are educational heuristics, not exact solvers or proven optimal solutions.

It was the CMP3005 term project (Fall 2023-24) of a three-person team. `CMP3005-term project.docx` is the assignment and `Grant Proposal.pdf` is the team's presentation.

| Script | Method | Constraint |
| --- | --- | --- |
| algorithm1.py | Random-swap search retaining the best cut encountered | Balanced group sizes |
| algorithm2.py | Laplacian eigenvectors and k-means | Non-empty groups, not necessarily balanced |
| algorithm3.py | Genetic search with repaired crossover and swap mutation | Balanced group sizes |

Balanced sizes differ by at most one. Edge weights are ignored. Spectral results cannot be fairly compared to balanced-search results without accounting for the different constraints.

## Run

Use Python 3.12 in a virtual environment:

```sh
python -m pip install -r requirements.txt pytest
python -m pytest -q
python algorithm1.py
python algorithm2.py
python algorithm3.py
```

Examples use a small path graph and fixed seeds. Importing a module does not run its demo. Dictionary results use node labels; spectral labels follow list(graph.nodes()) order. Use an integer k between 1 and the node count.

## Maintenance and limitations

The September 2026 maintenance pass repaired missing imports, obsolete SciPy arguments, dictionary crossover, selection and balance preservation; it added empty-cluster handling and deterministic tests. Earlier commits retain the original coursework. These repairs are not historical benchmark results.

Tests cover partition coverage, balance where promised, reproducibility, invalid inputs, known cut values and degenerate clustering. There is no guarantee of global optimality or large-graph performance. The dense spectral matrix is unsuitable for large graphs. The algorithms use module-level random generators; set random.seed and numpy.random.seed for repeatable experiments in a fixed environment.

import networkx as nx
import numpy as np
from scipy.linalg import eigh

def spectral_partitioning(graph, k):
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= len(graph):
        raise ValueError("k must be an integer from 1 to the number of nodes")
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError("Expected a simple undirected graph")
    laplacian_matrix = nx.laplacian_matrix(graph, weight=None).toarray().astype(float)

    # Compute the smallest k eigenvectors of the Laplacian matrix
    _, eigenvectors = eigh(laplacian_matrix, subset_by_index=[0, k-1])

    # Apply k-means clustering to the eigenvectors
    _, partition = kmeans(eigenvectors, k)

    return partition

def kmeans(data, k, max_iterations=100):
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or not np.isfinite(data).all() or not 1 <= k <= len(data) or max_iterations < 1:
        raise ValueError("Expected finite 2D data, valid k, and positive iteration count")
    # Randomly initialize cluster centroids
    centroids = data[np.random.choice(data.shape[0], k, replace=False)]

    for _ in range(max_iterations):
        # Assign each data point to the nearest centroid
        distances = np.linalg.norm(data[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)
        counts = np.bincount(labels, minlength=k)
        for empty in np.flatnonzero(counts == 0):
            candidates = np.flatnonzero(counts[labels] > 1)
            point = candidates[np.argmax(distances[candidates, labels[candidates]])]
            counts[labels[point]] -= 1
            labels[point] = empty
            counts[empty] += 1

        # Update centroids based on the mean of assigned points
        new_centroids = np.array([data[labels == i].mean(axis=0) for i in range(k)])

        # Check for convergence
        if np.all(centroids == new_centroids):
            break

        centroids = new_centroids

    return centroids, labels

# Example usage
if __name__ == "__main__":
    np.random.seed(42)
    graph = nx.path_graph(10)
    print("Final Partition:", spectral_partitioning(graph, 2))

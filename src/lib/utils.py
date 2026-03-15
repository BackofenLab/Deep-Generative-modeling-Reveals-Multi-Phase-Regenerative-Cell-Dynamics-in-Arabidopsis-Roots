import torch

from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

import leidenalg as la
import igraph as ig
from sklearn.neighbors import kneighbors_graph

from scanpy import AnnData

import numpy as np
import umap

def min_max_normalize(tensor: torch.tensor):
    min_val = tensor.min(dim=0, keepdim=True).values
    max_val = tensor.max(dim=0, keepdim=True).values

    normalized_tensor = (tensor - min_val) / (max_val - min_val)

    normalized_tensor[torch.isnan(normalized_tensor)] = 0
    return normalized_tensor

def cluster_knn(x, n_clusters=10, random_state=0):
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
        return kmeans.fit_predict(x)

def cluster_leiden(x, resolution=1.0, n_neighbors=10, objective=la.CPMVertexPartition, random_state=None):
    # TODO: do SNN instead
    # Build a k-nearest neighbors connectivity graph from the data.
    A = kneighbors_graph(x, n_neighbors=n_neighbors, mode='connectivity', include_self=False)
    
    # Ensure the graph is undirected by symmetrizing the adjacency matrix.
    A = A.maximum(A.T)
    
    # Convert the sparse matrix to COO format to extract the edge list.
    A_coo = A.tocoo()
    sources = A_coo.row.tolist()
    targets = A_coo.col.tolist()
    
    # Create an undirected graph with vertices corresponding to data points.
    G = ig.Graph(n=x.shape[0], edges=list(zip(sources, targets)), directed=False)
    
    # Set uniform weight for every edge.
    G.es["weight"] = [1.0] * G.ecount()
    
    # Use the Leiden algorithm
    partition = la.find_partition(G, objective, resolution_parameter=resolution, weights='weight', seed=random_state)
    
    # Extract and return the cluster labels.
    clusters = np.array(partition.membership)
    return clusters

def reverse_dict(d):
  reversed_d = {}
  for key, value in d.items():
    reversed_d[value] = key
  return reversed_d

def apply_tsne(z: torch.Tensor, n_components=2, perplexity=30.0, learning_rate=200.0):
    z = z.detach().cpu().numpy()
        
    reducer = TSNE(n_components=n_components, perplexity=perplexity, learning_rate=learning_rate)
    z_tsne = reducer.fit_transform(z)
    return z_tsne

def apply_umap(z: torch.Tensor, n_components=2, n_neighbors=15, min_dist=0.1, metric='euclidean', spread=1.0, random_state=None):
        z = z.detach().cpu().numpy()
        reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist,
                                metric=metric, spread=spread, random_state=random_state)
        z_umap = reducer.fit_transform(z)
            
        return z_umap
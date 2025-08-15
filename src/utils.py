import torch
from torch_geometric.utils import degree
from scipy.sparse.csgraph import shortest_path
import numpy as np

def add_centrality_encoding(data, max_degree=128):
    """
    Adds degree centrality encoding to the graph data.
    """
    deg = degree(data.edge_index[0], data.num_nodes, dtype=torch.long)
    deg = torch.clamp(deg, max=max_degree)
    data.centrality_encoding = deg
    return data

def add_spatial_encoding(data, max_path_distance=5):
    """
    Adds spatial encoding based on shortest path distance.
    This is computationally expensive and should be pre-calculated.
    """
    # Create an adjacency matrix
    adj = torch.zeros((data.num_nodes, data.num_nodes), dtype=torch.int)
    adj[data.edge_index[0], data.edge_index[1]] = 1
    
    # Calculate shortest path distances
    sp_matrix = shortest_path(csgraph=adj.numpy(), directed=False, unweighted=True)
    sp_matrix = torch.from_numpy(sp_matrix).long()
    
    # Clamp distance and set disconnected nodes to max_path_distance + 1
    sp_matrix[sp_matrix > max_path_distance] = max_path_distance
    sp_matrix[sp_matrix == 0] = max_path_distance + 1 # For disconnected nodes
    
    # Set diagonal to 0
    sp_matrix.fill_diagonal_(0)
    
    data.spatial_encoding = sp_matrix
    return data
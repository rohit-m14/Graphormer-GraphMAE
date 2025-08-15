import os
import torch
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.data import Data
from src.utils import add_centrality_encoding, add_spatial_encoding

def get_dataset(name: str, root: str = 'data/') -> Data:
    """
    Loads the specified OGB dataset and preprocesses it with Graphormer encodings.
    Caches the preprocessed data for faster subsequent loading.
    """
    path = os.path.join(root, name, 'processed', 'data_processed.pt')
    
    if os.path.exists(path):
        print("Loading preprocessed data...")
        data = torch.load(path)
        return data

    print("Downloading and preprocessing data...")
    dataset = PygNodePropPredDataset(name=name, root=os.path.join(root, name))
    data = dataset[0]

    # Add Graphormer encodings
    print("Adding centrality encoding...")
    data = add_centrality_encoding(data)
    
    print("Adding spatial encoding (this may take a while)...")
    data = add_spatial_encoding(data)

    # Save the processed data
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(data, path)
    print(f"Saved preprocessed data to {path}")
    
    return data
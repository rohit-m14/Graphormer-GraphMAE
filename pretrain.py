import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
from tqdm import tqdm

from src.data import get_dataset
from src.model import GraphormerEncoder
from src.pretraining import GraphMAE

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = get_dataset(args.dataset_name).to(device)
    
    encoder = GraphormerEncoder(
        num_node_features=data.x.size(1),
        num_centrality=129, # max_degree + 1
        dim_model=args.dim_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads
    )
    
    model = GraphMAE(encoder, decoder_dim=args.dim_model, mask_rate=args.mask_rate, replace_rate=0.0).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    print("Starting GraphMAE Pretraining...")
    min_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = model(data.x, data.centrality_encoding, data.spatial_encoding)
        loss.backward()
        optimizer.step()
        
        print(f"Epoch {epoch}/{args.epochs}, Loss: {loss.item():.4f}")

        if loss.item() < min_loss:
            min_loss = loss.item()
            torch.save(model.encoder.state_dict(), f"checkpoints/pretrained/{args.dataset_name}_best_encoder.pt")
            print("Saved new best model checkpoint.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="ogbn-arxiv")
    parser.add_argument("--dim_model", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--mask_rate", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    main(args)
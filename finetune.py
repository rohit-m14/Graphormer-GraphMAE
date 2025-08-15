import torch
import torch.nn as nn
import torch.optim as optim
import argparse
from sklearn.metrics import accuracy_score

from src.data import get_dataset
from src.model import GraphormerEncoder

class NodeClassifier(nn.Module):
    def __init__(self, encoder, hidden_dim, num_classes):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Sequential(
            nn.Linear(encoder.node_emb.out_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, x, centrality, spatial):
        encoded = self.encoder(x, centrality, spatial)
        return self.classifier(encoded)

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = get_dataset(args.dataset_name).to(device)
    
    split_idx = data.split_idx # OGB-provided splits
    train_idx, val_idx, test_idx = split_idx["train"], split_idx["valid"], split_idx["test"]
    
    encoder = GraphormerEncoder(
        num_node_features=data.x.size(1),
        num_centrality=129,
        dim_model=args.dim_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads
    )
    
    if args.pretrained_ckpt:
        print("Loading pretrained encoder weights...")
        encoder.load_state_dict(torch.load(args.pretrained_ckpt, map_location=device))
        
    model = NodeClassifier(encoder, args.dim_model, data.y.max().item() + 1).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    print("Starting Fine-tuning...")
    best_val_acc = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.centrality_encoding, data.spatial_encoding)
        loss = loss_fn(out[train_idx], data.y.squeeze()[train_idx])
        loss.backward()
        optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            pred = model(data.x, data.centrality_encoding, data.spatial_encoding).argmax(dim=-1)
            val_acc = accuracy_score(data.y.cpu().squeeze()[val_idx], pred.cpu()[val_idx])
        
        print(f"Epoch {epoch}/{args.epochs}, Loss: {loss.item():.4f}, Val Acc: {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f"checkpoints/finetuned/{args.dataset_name}_best_finetuned.pt")
            print("Saved new best fine-tuned model.")

    # Test with best model
    model.load_state_dict(torch.load(f"checkpoints/finetuned/{args.dataset_name}_best_finetuned.pt"))
    model.eval()
    with torch.no_grad():
        pred = model(data.x, data.centrality_encoding, data.spatial_encoding).argmax(dim=-1)
        test_acc = accuracy_score(data.y.cpu().squeeze()[test_idx], pred.cpu()[test_idx])
    print(f"\nFinal Test Accuracy: {test_acc:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="ogbn-arxiv")
    parser.add_argument("--pretrained_ckpt", type=str, help="Path to pretrained encoder checkpoint")
    parser.add_argument("--dim_model", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    main(args)
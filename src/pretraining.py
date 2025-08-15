import torch
import torch.nn as nn

class GraphMAE(nn.Module):
    def __init__(self, encoder, decoder_dim, mask_rate, replace_rate):
        super().__init__()
        self.encoder = encoder
        self.mask_rate = mask_rate
        self.replace_rate = replace_rate
        
        self.enc_to_dec = nn.Linear(encoder.node_emb.out_features, decoder_dim)
        self.decoder = nn.Linear(decoder_dim, encoder.node_emb.in_features)
        
        self.mask_token = nn.Parameter(torch.zeros(1, encoder.node_emb.in_features))
        self.loss_fn = nn.MSELoss()

    def forward(self, x, centrality, spatial):
        # 1. Masking
        num_nodes = x.size(0)
        perm = torch.randperm(num_nodes, device=x.device)
        num_mask_nodes = int(self.mask_rate * num_nodes)
        masked_nodes = perm[:num_mask_nodes]

        x_corrupted = x.clone()
        x_corrupted[masked_nodes] = self.mask_token

        # 2. Encoding
        encoded_nodes = self.encoder(x_corrupted, centrality, spatial)

        # 3. Decoding and Loss Calculation
        masked_encoded = encoded_nodes[masked_nodes]
        recon_features = self.decoder(self.enc_to_dec(masked_encoded))
        
        gt_features = x[masked_nodes]
        loss = self.loss_fn(recon_features, gt_features)
        
        return loss
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.layers import NeuroGraphBlock, EdgeAttentionPooling

class BrainNet(nn.Module):
    def __init__(self, num_nodes=111, input_dim=111, hidden_dim=64, num_layers=3, num_classes=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList([NeuroGraphBlock(num_nodes, hidden_dim, dropout=dropout-0.1) for _ in range(num_layers)])
        self.pooling = EdgeAttentionPooling(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x, l_ps, l_ns, l_pd, l_nd):
        x = self.embedding(x)
        all_view_weights = []
        for layer in self.layers:
            x, v_weights = layer(x, l_ps, l_ns, l_pd, l_nd)
            all_view_weights.append(v_weights)
        stacked_view_weights = torch.stack(all_view_weights, dim=1) # (B, Num_Layers, 4)

        feat, edge_weights = self.pooling(x)
        out = self.classifier(feat)
        return out, stacked_view_weights, edge_weights

class BrainNetWrapper(nn.Module):
    def __init__(self, original_model):
        super().__init__()
        self.model = original_model

    def _get_laplacian(self, A, mode='smooth'):
        B, N, _ = A.shape
        I = torch.eye(N, device=A.device).unsqueeze(0).expand(B, N, N)
        A_no_diag = A * (1 - I)
        D = torch.sum(A_no_diag, dim=-1) + 1e-6
        D_inv_sqrt = 1.0 / torch.sqrt(D)
        A_norm = A_no_diag * D_inv_sqrt.unsqueeze(2) * D_inv_sqrt.unsqueeze(1)
        if mode == 'smooth': return I + A_norm
        else: return I - A_norm

    def forward(self, x_init):
        A_pos = F.relu(x_init)
        A_neg = F.relu(-x_init)

        l_ps = self._get_laplacian(A_pos, mode='smooth')
        l_ns = self._get_laplacian(A_neg, mode='smooth')
        l_pd = self._get_laplacian(A_pos, mode='diff')
        l_nd = self._get_laplacian(A_neg, mode='diff')

        out, _, _ = self.model(x_init, l_ps, l_ns, l_pd, l_nd)
        return out
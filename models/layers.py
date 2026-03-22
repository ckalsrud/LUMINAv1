import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleLocallMixer(nn.Module): 
    def __init__(self, hidden_dim, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2, dilation=2)
        self.conv3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=5, dilation=5)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.combine = nn.Linear(hidden_dim * 3, hidden_dim)

    def forward(self, x):
        c1 = self.act(self.conv1(x))
        c2 = self.act(self.conv2(x))
        c3 = self.act(self.conv3(x))
        combined = torch.cat([c1, c2, c3], dim=1).transpose(1, 2)
        out = self.combine(combined).transpose(1, 2)
        return self.dropout(out)

class ViewAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    def forward(self, h_list):
        stacked = torch.stack(h_list, dim=1) # (B, 4, N, C)
        scores = self.attn_net(stacked).squeeze(-1) # (B, 4, N)
        weights = F.softmax(scores, dim=1)
        out = (stacked * weights.unsqueeze(-1)).sum(dim=1)
        global_view_weights = weights.mean(dim=-1) # (B, 4)
        return out, global_view_weights

class EdgeAttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
    def forward(self, x):
        B, N, C = x.shape
        Q, K = self.q_proj(x), self.k_proj(x)
        attn_scores = torch.bmm(Q, K.transpose(1, 2)) / (C ** 0.5)
        edge_weights = F.softmax(attn_scores, dim=-1) # (B, 111, 111)
        node_feats = torch.bmm(edge_weights, x)
        graph_feat = node_feats.mean(dim=1)
        return graph_feat, edge_weights

class NeuroGraphBlock(nn.Module):
    def __init__(self, num_nodes, hidden_dim, dropout=0.2):
        super().__init__()
        self.temporal_mixer = MultiScaleLocalMixer(hidden_dim, dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.lin_pos_smooth = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_neg_smooth = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_pos_diff   = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_neg_diff   = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.view_attention = ViewAttention(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), 
            nn.GELU(), 
            nn.Dropout(dropout), 
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.norm3 = nn.LayerNorm(hidden_dim)

    def forward(self, x, l_ps, l_ns, l_pd, l_nd):
        residual = x
        x_T = self.temporal_mixer(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = self.norm1(x_T + residual)
        residual = x

        h1 = torch.bmm(l_ps, self.lin_pos_smooth(x))
        h2 = torch.bmm(l_ns, self.lin_neg_smooth(x))
        h3 = torch.bmm(l_pd, self.lin_pos_diff(x))
        h4 = torch.bmm(l_nd, self.lin_neg_diff(x))

        x_spatial, view_weights = self.view_attention([h1, h2, h3, h4])
        x = self.norm2(x_spatial + residual)

        residual = x
        x = self.norm3(self.mlp(x) + residual)
        return x, view_weights
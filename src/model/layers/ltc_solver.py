# this version is more correct, as it it more similar to the paper.

import torch
import torch.nn as nn
import torch.nn.functional as F


class LTCRNN(nn.Module):
    """
    LTC as an RNN over sequence
    Input:  [B, T, D]
    Output: [B, D] (final hidden state)
    """

    def __init__(self, dim, hidden_dim=None, L=4, dt=0.01, drop=0.0):
        super().__init__()

        self.dim = dim

        # --- NEW: paper-style parameters ---
        self.W_r = nn.Linear(dim, dim, bias=False)  # recurrent
        self.W_i = nn.Linear(dim, dim, bias=False)  # input
        self.bias = nn.Parameter(torch.zeros(dim))  # bias

        # new bigger gates:
        # for h
        # self.fc1_h = nn.Linear(dim, 2 * dim)
        # self.fc2_h = nn.Linear(2 * dim, dim)

        # # for x
        # self.fc1_x = nn.Linear(dim, 2 * dim)
        # self.fc2_x = nn.Linear(2 * dim, dim)

        self.drop = nn.Dropout(drop)

        # LTC parameters
        self.A = nn.Parameter(torch.randn(dim))
        self.tau = nn.Parameter(torch.ones(dim))
        # self.tau_raw = nn.Parameter(torch.zeros(dim))

        self.L = L
        # self.dt_raw = nn.Parameter(torch.tensor(-2.1972245))  # init small
        # self.dt = torch.sigmoid(self.dt_raw) 
        self.dt = dt
        # projection layer after ltc steps
        # self.proj = nn.Sequential(
        #     nn.Linear(dim, dim),
        
        #     nn.GELU(),
        #     nn.Linear(dim, dim),
            
        # )

    # def new_gate(self, h, x):
    #     # h branch
    #     h_feat = self.fc1_h(h)
    #     h_feat = F.gelu(h_feat)
    #     h_feat = self.fc2_h(h_feat)

    #     # x branch
    #     x_feat = self.fc1_x(x)
    #     x_feat = F.gelu(x_feat)
    #     x_feat = self.fc2_x(x_feat)

    #     # combine
    #     f = h_feat + x_feat + self.bias
    #     f = self.drop(f)

    #     return torch.tanh(f)
    
    def gate(self, h, x):
        """
        Paper version:
        f = tanh(W_r h + W_i x + b)
        """
        f = self.W_r(h) + self.W_i(x) + self.bias
        f = self.drop(f)
        return torch.tanh(f)

    def fused_step(self, h, x):
        """
        One LTC update step (Eq. 3)
        """
        # dt = torch.sigmoid(self.dt_raw) 
        f = self.gate(h, x)

        numerator = h + self.dt * f * self.A
        denominator = 1 + self.dt * (1.0 / self.tau + f)

        h_next = numerator / denominator
        return h_next


#  New Fused Function to prevent Nan during training.
    # def fused_step(self, h, x):
    

    #     # --- safe tau ---
    #     tau = F.softplus(self.tau) + 1e-4   # ensures tau > 0

    #     # --- gate ---
    #     f = self.gate(h, x)

    #     # --- stabilize A ---
    #     A = torch.tanh(self.A)  # prevents explosion

    #     # --- compute safely ---
    #     numerator = h + self.dt * f * A

    #     denominator = 1 + self.dt * (1.0 / tau + f)
    #     denominator = torch.clamp(denominator, min=1e-4)

    #     h_next = numerator / denominator

    #     # --- optional safety net (recommended) ---
    #     h_next = torch.nan_to_num(h_next, nan=0.0, posinf=1e4, neginf=-1e4)

    #     return h_next

    def forward(self, x):
        """
        x: [B, T, D]
        """

        B, T, D = x.shape

        # initialize hidden state
        h = torch.zeros(B, D, device=x.device)

        for t in range(T):
            x_t = x[:, t, :]   # [B, D]

            # Final hidden state after L × T updates is returned
            # solve LTC with L internal steps
            for _ in range(self.L):
                h = self.fused_step(h, x_t)
        # return self.proj(h)

        return h
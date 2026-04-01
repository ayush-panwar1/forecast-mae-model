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

    def __init__(self, dim, hidden_dim=None, L=4, dt=0.1, drop=0.0):
        super().__init__()

        self.dim = dim

        # --- NEW: paper-style parameters ---
        self.W_r = nn.Linear(dim, dim, bias=False)  # recurrent
        self.W_i = nn.Linear(dim, dim, bias=False)  # input
        self.bias = nn.Parameter(torch.zeros(dim))  # bias

        self.drop = nn.Dropout(drop)

        # LTC parameters
        self.A = nn.Parameter(torch.randn(dim))
        self.tau = nn.Parameter(torch.ones(dim))

        self.L = L
        self.dt = dt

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

        f = self.gate(h, x)

        numerator = h + self.dt * f * self.A
        denominator = 1 + self.dt * (1.0 / self.tau + f)

        h_next = numerator / denominator
        return h_next

    def forward(self, x):
        """
        x: [B, T, D]
        """

        B, T, D = x.shape

        # initialize hidden state
        h = torch.zeros(B, D, device=x.device)

        for t in range(T):
            x_t = x[:, t, :]   # [B, D]

            # solve LTC with L internal steps
            for _ in range(self.L):
                h = self.fused_step(h, x_t)

        return h
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# NEW: Sequence LTC (does NOT modify your original LTC file)
# =========================================================
class LTCRNNSeq(nn.Module):
    """
    LTC as sequence model
    Input:  [B, T, D]
    Output: [B, T, D]
    """

    def __init__(self, dim, L=4, dt=0.01, drop=0.0):
        super().__init__()

        self.dim = dim
        self.L = L
        self.dt = dt

        # paper-style parameters
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_i = nn.Linear(dim, dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(dim))

        # self.A = nn.Parameter(torch.randn(dim))
        self.A = nn.Parameter(torch.ones(dim) * 0.1)
        self.tau = nn.Parameter(torch.ones(dim))

        self.drop = nn.Dropout(drop)

    def gate(self, h, x):
        f = self.W_r(h) + self.W_i(x) + self.bias
        f = self.drop(f)
        return torch.tanh(f)

    def fused_step(self, h, x):
        tau = F.softplus(self.tau) + 1e-4

        f = self.gate(h, x)

        numerator = h + self.dt * f * self.A
        denominator = 1 + self.dt * (1.0 / tau + f)
        denominator = torch.clamp(denominator, min=1e-4)

        return numerator / denominator

    def forward(self, x):
        """
        x: [B, T, D]
        """
        B, T, D = x.shape

        # h = torch.zeros(B, D, device=x.device)
        h = x[:, 0, :]  
        outputs = []

        for t in range(T):
            x_t = x[:, t, :]

            for _ in range(self.L):
                h = self.fused_step(h, x_t)

            outputs.append(h)

        h_seq = torch.stack(outputs, dim=1)  # [B, T, D]
        return h_seq


# =========================================================
# Trajectory LTC Refiner
# =========================================================
class TrajectoryLTC(nn.Module):
    """
    Refines predicted trajectories using LTC dynamics
    """

    def __init__(self, dim=2, hidden_dim=64, L=4):
        super().__init__()

        # input projection
        self.input_proj = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # sequence LTC
        self.ltc = LTCRNNSeq(dim=hidden_dim, L=L)

        # output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, traj):
        """
        traj: [B, T, 2] OR [B*K, T, 2]
        """

        # optional: add velocity (strong improvement)
        vel = traj[:, 1:] - traj[:, :-1]
        vel = torch.cat([vel[:, :1], vel], dim=1)

        x = torch.cat([traj, vel], dim=-1)  # [B, T, 4]

        x = self.input_proj(x)              # [B, T, hidden]
        h = self.ltc(x)                    # [B, T, hidden]

        out = self.output_proj(h)          # [B, T, 2]

        return traj + out  # residual refinement
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers.agent_embedding import AgentEmbeddingLayer
from .layers.lane_embedding import LaneEmbeddingLayer
from .layers.multimodal_decoder import MultimodalDecoder
from .layers.transformer_blocks import Block
from .layers.TrajectoryLTC import TrajectoryLTC

class ModelForecast(nn.Module):
    def __init__(
        self,
        embed_dim=128,
        encoder_depth=4,
        num_heads=8,
        mlp_ratio=4.0,
        qkv_bias=False,
        drop_path=0.2,
        future_steps: int = 60,
    ) -> None:
        super().__init__()
        self.hist_embed = AgentEmbeddingLayer(
            4, embed_dim // 4, drop_path_rate=drop_path
        )
        self.lane_embed = LaneEmbeddingLayer(3, embed_dim)
        # positinal embedding has 17,152 parameters
        self.pos_embed = nn.Sequential(
            nn.Linear(4, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        for i in range(10):
            print(i)
        dpr = [x.item() for x in torch.linspace(0, drop_path, encoder_depth)]
        self.blocks = nn.ModuleList(
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop_path=dpr[i],
            )
            for i in range(encoder_depth)
        )
        self.norm = nn.LayerNorm(embed_dim)
        # single learnable scalar
        # self.g = nn.Parameter(torch.tensor(0.5))
        # self.gates = nn.Parameter(torch.ones(4) * 0.5)
        # self.gates = nn.Parameter(torch.ones(len(self.blocks)) * 2.0)
        # self.gate_linear = nn.Linear(2*embed_dim, 1)
        
        # learnable RK2 step size (scalar)
        # self.alpha = nn.Parameter(torch.tensor(0.001))

        self.traj_refiner = TrajectoryLTC(dim=2, hidden_dim=64, L=4)

        self.actor_type_embed = nn.Parameter(torch.Tensor(4, embed_dim))
        self.lane_type_embed = nn.Parameter(torch.Tensor(1, 1, embed_dim))

        self.decoder = MultimodalDecoder(embed_dim, future_steps)
        self.dense_predictor = nn.Sequential(
            nn.Linear(embed_dim, 256), nn.ReLU(), nn.Linear(256, future_steps * 2)
        )

        self.initialize_weights()

    def initialize_weights(self):
        nn.init.normal_(self.actor_type_embed, std=0.02)
        nn.init.normal_(self.lane_type_embed, std=0.02)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def load_from_checkpoint(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")["state_dict"]
        state_dict = {
            k[len("net.") :]: v for k, v in ckpt.items() if k.startswith("net.")
        }
        return self.load_state_dict(state_dict=state_dict, strict=False)


    def RK2(self,block,key_padding_mask,x,gate_idx):
        # x_encoder = blk(x_encoder, key_padding_mask=key_padding_mask)
        f1 = (block(x,key_padding_mask=key_padding_mask))
        f2 = (block(x+f1,key_padding_mask=key_padding_mask))
        
        # learnable step size (bounded)
        # alpha = torch.sigmoid(self.alpha)

        return x + (f1 + f2)
        # return x + f1 +f2
         # concatenate along feature dimension
        # cat = torch.cat([f1, f2], dim=-1)   # [B, T, 2D]

        # compute scalar gate
        # g = torch.sigmoid(self.gate_linear(cat))  # [B, T, 1]

        # convert to single scalar
        # g = g.mean()   
        # RK update
        # x_next = x + g * f1 + (1 - g) * f2

        # return x_next
        # g = torch.sigmoid(self.gates[gate_idx])
        
        # return x + f1 + f2
        # return x + g * f1 + (1 - g) * f2

        
    
    def RK4(self,block,Key_padding_mask,x):
        f1 = block(x,key_padding_mask=Key_padding_mask)
        f2 = block(x+0.5*f1,key_padding_mask = Key_padding_mask)
        f3 = block(x+ 0.5*f2,key_padding_mask = Key_padding_mask)
        f4 = block(x+f3,key_padding_mask = Key_padding_mask)
        return x + (f1 + 2*f2 + 2*f3 + f4)/6

    
    def forward(self, data):
        hist_padding_mask = data["x_padding_mask"][:, :, :50]
        hist_key_padding_mask = data["x_key_padding_mask"]
        hist_feat = torch.cat(
            [
                data["x"],
                data["x_velocity_diff"][..., None],
                ~hist_padding_mask[..., None],
            ],
            dim=-1,
        )

        B, N, L, D = hist_feat.shape
        hist_feat = hist_feat.view(B * N, L, D)
        hist_feat_key_padding = hist_key_padding_mask.view(B * N)
        actor_feat = self.hist_embed(
            hist_feat[~hist_feat_key_padding].permute(0, 2, 1).contiguous()
        )
        actor_feat_tmp = torch.zeros(
            B * N, actor_feat.shape[-1], device=actor_feat.device
        )
        actor_feat_tmp[~hist_feat_key_padding] = actor_feat
        actor_feat = actor_feat_tmp.view(B, N, actor_feat.shape[-1])

        lane_padding_mask = data["lane_padding_mask"]
        lane_normalized = data["lane_positions"] - data["lane_centers"].unsqueeze(-2)
        lane_normalized = torch.cat(
            [lane_normalized, ~lane_padding_mask[..., None]], dim=-1
        )
        B, M, L, D = lane_normalized.shape
        lane_feat = self.lane_embed(lane_normalized.view(-1, L, D).contiguous())
        lane_feat = lane_feat.view(B, M, -1)

        x_centers = torch.cat([data["x_centers"], data["lane_centers"]], dim=1)
        angles = torch.cat([data["x_angles"][:, :, 49], data["lane_angles"]], dim=1)
        x_angles = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
        pos_feat = torch.cat([x_centers, x_angles], dim=-1)
        pos_embed = self.pos_embed(pos_feat)

        actor_type_embed = self.actor_type_embed[data["x_attr"][..., 2].long()]
        lane_type_embed = self.lane_type_embed.repeat(B, M, 1)
        actor_feat += actor_type_embed
        lane_feat += lane_type_embed

        x_encoder = torch.cat([actor_feat, lane_feat], dim=1)
        key_padding_mask = torch.cat(
            [data["x_key_padding_mask"], data["lane_key_padding_mask"]], dim=1
        )

        x_encoder = x_encoder + pos_embed
        

        for idx, blk in enumerate(self.blocks):
            x_encoder = self.RK2(blk, key_padding_mask,x_encoder,idx)
        
        


        # for blk in self.blocks:
        #     x_encoder = blk(x_encoder, key_padding_mask=key_padding_mask)
        x_encoder = self.norm(x_encoder)

        x_agent = x_encoder[:, 0]
        y_hat, pi = self.decoder(x_agent)

        #  ltc after decoder:
        B, K, T, _ = y_hat.shape

        # flatten modes
        y_hat_flat = y_hat.view(B * K, T, 2)

        # refine
        y_hat_refined = self.traj_refiner(y_hat_flat)

        # reshape back
        y_hat = y_hat_refined.view(B, K, T, 2)
        # ###

        x_others = x_encoder[:, 1:N]
        y_hat_others = self.dense_predictor(x_others).view(B, -1, 60, 2)

        return {
            "y_hat": y_hat,
            "pi": pi,
            "y_hat_others": y_hat_others,
        }

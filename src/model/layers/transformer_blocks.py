from typing import Optional

import torch
import torch.nn as nn
from timm.models.layers import DropPath
from torch import Tensor

class Mlp(nn.Module):
    """MLP as used in Vision Transformer, MLP-Mixer and related networks"""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        post_norm=False,
    ):
        super().__init__()
        self.post_norm = post_norm

        self.norm1 = norm_layer(dim)
        self.attn = torch.nn.MultiheadAttention(
            dim,
            num_heads=num_heads,
            add_bias_kv=qkv_bias,
            dropout=attn_drop,
            batch_first=True,
        )
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        
        # new attribue for XSA
        # self.num_heads = num_heads
        # self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        # self.proj = nn.Linear(dim, dim)

    # def forward_pre(
    #     self,
    #     src,
    #     mask: Optional[Tensor] = None,
    #     key_padding_mask: Optional[Tensor] = None,
    # ):
    #     src2 = self.norm1(src)
    #     src2 = self.attn(
    #         query=src2,
    #         key=src2,
    #         value=src2,
    #         attn_mask=mask,
    #         key_padding_mask=key_padding_mask,
    #     )[0]
    #     src = src + self.drop_path1(src2)
    #     src = src + self.drop_path2(self.mlp(self.norm2(src)))
    #     return src

# new forward function with XSA:

#     def forward_pre(
#     self,
#     src,
#     mask: Optional[Tensor] = None,
#     key_padding_mask: Optional[Tensor] = None,
# ):
#         B, T, D = src.shape
#         H = self.num_heads
#         head_dim = D // H

#         # ---- norm ----
#         src2 = self.norm1(src)

#         # ---- QKV ----
#         qkv = self.qkv(src2)  # [B, T, 3D]
#         qkv = qkv.reshape(B, T, 3, H, head_dim).permute(2, 0, 3, 1, 4)
#         q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, T, D/H]

#         # ---- attention ----
#         attn = torch.nn.functional.scaled_dot_product_attention(
#             q, k, v,
#             attn_mask=mask,
#             is_causal=False
#         )

#         # ---- XSA ----
#         v_norm = torch.nn.functional.normalize(v, dim=-1, eps=1e-6)
#         proj = (attn * v_norm).sum(dim=-1, keepdim=True)
#         z = attn - proj * v_norm

#         # ---- merge heads ----
#         z = z.transpose(1, 2).reshape(B, T, D)

#         # ---- projection ----
#         attn_out = self.proj(z)
#         attn_out = self.drop_path1(attn_out)

#         # ---- MLP ----
#         mlp_out = self.mlp(self.norm2(src + attn_out))
#         mlp_out = self.drop_path2(mlp_out)

#         return attn_out + mlp_out



    def forward_pre(
    self,
    src,
    mask: Optional[Tensor] = None,
    key_padding_mask: Optional[Tensor] = None,
):
    # Attention part
        src2 = self.norm1(src)
        attn_out = self.attn(
            query=src2,
            key=src2,
            value=src2,
            attn_mask=mask,
            key_padding_mask=key_padding_mask,
        )[0]

        attn_out = self.drop_path1(attn_out)
        # MLP part
        mlp_out = self.mlp(self.norm2(src + attn_out))
        mlp_out = self.drop_path2(mlp_out)

        # return only the transformation
        return attn_out + mlp_out

    # def forward_post(
    #     self,
    #     src,
    #     mask: Optional[Tensor] = None,
    #     key_padding_mask: Optional[Tensor] = None,
    # ):
    #     src2 = self.attn(
    #         query=src,
    #         key=src,
    #         value=src,
    #         attn_mask=mask,
    #         key_padding_mask=key_padding_mask,
    #     )[0]
    #     src = src + self.drop_path1(self.norm1(src2))
    #     src = src + self.drop_path2(self.norm2(self.mlp(src)))
    #     return src


#     def forward_post(
#     self,
#     src,
#     mask: Optional[Tensor] = None,
#     key_padding_mask: Optional[Tensor] = None,
# ):
#         # Attention
#         src2 = self.attn(
#             query=src,
#             key=src,
#             value=src,
#             attn_mask=mask,
#             key_padding_mask=key_padding_mask,
#         )[0]

#         attn_out = self.drop_path1(self.norm1(src2))

#         # MLP
#         mlp_out = self.mlp(src)
#         mlp_out = self.norm2(mlp_out)
#         mlp_out = self.drop_path2(mlp_out)

#         # Return only the transformation
#         return attn_out + mlp_out

    def forward(
        self,
        src,
        mask: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
    ):
        # if self.post_norm:
            # return self.forward_post(
            #     src=src, mask=mask, key_padding_mask=key_padding_mask
            # )

        return self.forward_pre(src=src, mask=mask, key_padding_mask=key_padding_mask)

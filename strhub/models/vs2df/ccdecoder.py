import torch
import torch.nn as nn
from typing import Optional, Any
from .modules import TokenEmbedding
from transformers import GPT2Config
from transformers.models.gpt2.modeling_gpt2 import GPT2Block
import torch.nn.functional as F
from strhub.models.utils import init_weights

class ConvBlock(nn.Module):

    def __init__(self, embed_dim: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        # 因果卷积：只访问当前和过去的 token
        self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size, padding=0, bias=False)
        self.padding = kernel_size - 1  # 左侧填充大小
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, embed_dim]
        residual = x
        # 左侧填充以实现因果卷积
        x = F.pad(x.transpose(1, 2), (self.padding, 0), mode='constant', value=0)  # [batch_size, embed_dim, seq_len + padding]
        x = self.conv(x)  # [batch_size, embed_dim, seq_len]
        x = x.transpose(1, 2)  # [batch_size, seq_len, embed_dim]
        x = self.norm1(x)
        x = self.dropout(x)
        x = x + residual

        residual = x
        x = self.ffn(x)
        x = self.norm2(x)
        x = self.dropout(x)
        x = x + residual
        return x

class CCDecoder(nn.Module):

    def __init__(
        self,
        num_tokens: int,
        max_label_length: int,
        embed_dim: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        mlp_ratio: int,
        dropout: float,
        num_conv_layers: int = 3,
        conv_kernel_size: int = 3,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.max_label_length = max_label_length
        self.embed_dim = embed_dim

        self.text_embed = TokenEmbedding(num_tokens, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_label_length + 128 + 1, embed_dim))
        
        # 混合解码器：因果卷积层 + Transformer 层
        self.decoder = nn.ModuleList()
        for _ in range(min(num_conv_layers, num_hidden_layers)):
            self.decoder.append(ConvBlock(embed_dim, conv_kernel_size, dropout))
        config = GPT2Config(
            vocab_size=num_tokens,
            n_embd=embed_dim,
            n_layer=num_hidden_layers - num_conv_layers,
            n_head=num_attention_heads,
            n_inner=embed_dim * mlp_ratio,
            max_position_embeddings=max_label_length + 128 + 1,
            attn_pdrop=dropout,
            resid_pdrop=dropout,
            layer_norm_epsilon=1e-5,
            activation_function='gelu_new',
        )
        for i in range(num_hidden_layers - num_conv_layers):
            self.decoder.append(GPT2Block(config, layer_idx=i))
        
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_tokens - 2)
        # 初始化
        self.apply(init_weights)  # 显式初始化所有参数，包括 GPT2Block
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def decode(
        self,
        patch_embed: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        causal: bool = True,
        return_logits: bool = False,
        return_current_step: bool = False
    ) -> torch.Tensor:
        batch_size, num_patches, _ = patch_embed.shape
        text_emb = self.text_embed(input_ids)
        seq_len = input_ids.shape[1]
        total_seq_len = num_patches + seq_len
        
        assert total_seq_len <= self.pos_embed.shape[1]
        inputs_emb = torch.cat([patch_embed, text_emb], dim=1) + self.pos_embed[:, :total_seq_len]
        inputs_emb = self.dropout(inputs_emb)
        
        if attention_mask is not None:
            assert attention_mask.shape[1] == total_seq_len, f"Expected attention_mask shape [bs, {total_seq_len}], got {attention_mask.shape}"
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(1).float()
            attention_mask = (1.0 - attention_mask) * torch.finfo(inputs_emb.dtype).min
        
        if causal:
            causal_mask = torch.triu(torch.ones(total_seq_len, total_seq_len, device=inputs_emb.device), 1)
            causal_mask = causal_mask.unsqueeze(0).unsqueeze(0).float() * torch.finfo(inputs_emb.dtype).min
            attention_mask = causal_mask if attention_mask is None else torch.minimum(attention_mask, causal_mask)

        hidden_states = inputs_emb
        for layer in self.decoder:
            if isinstance(layer, ConvBlock):
                # 卷积层通过因果卷积自带因果性，无需额外掩码
                hidden_states = layer(hidden_states)
            else:
                # Transformer 层使用 attention_mask
                hidden_states = layer(hidden_states, attention_mask=attention_mask)[0]
        text_hidden = self.norm(hidden_states[:, num_patches:])
        if return_current_step:
            return text_hidden[:, -1:]
        return self.head(text_hidden) if return_logits else text_hidden
    


    
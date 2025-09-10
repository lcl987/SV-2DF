from functools import partial
from typing import Optional, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from timm.models.helpers import named_apply

from strhub.data.utils import Tokenizer
from strhub.models.utils import init_weights

from .modules import Decoder, DecoderLayer, TokenEmbedding
from .svtrv2_lnconv_two33 import SVTRv2LNConvTwo33
from .ccdecoder import CCDecoder
from .fusion import FusionModule

class VS2DF(nn.Module):

    def __init__(
        self,
        num_tokens: int,
        max_label_length: int,
        img_size: Sequence[int],
        patch_size: Sequence[int],
        embed_dim: int,
        enc_num_heads: int,
        enc_mlp_ratio: int,
        enc_depth: int,
        dec_num_heads: int,
        dec_mlp_ratio: int,
        dec_depth: int,
        decode_ar: bool,
        dropout: float,

        depths: Sequence[int],  # 新增：SVTRv2 的 depths
        dims: Sequence[int],    # 新增：SVTRv2 的 dims
        mixer: Sequence[Sequence[str]],  # 新增：SVTRv2 的 mixer
        local_k: Sequence[Sequence[int]],  # 新增：SVTRv2 的 local_k
        sub_k: Sequence[Sequence[int]],    # 新增：SVTRv2 的 sub_k
        num_heads: Sequence[int],          # 新增：SVTRv2 的 num_heads
        use_pos_embed: bool,               # 新增：SVTRv2 的 use_pos_embed
        last_stage: bool,                  # 新增：SVTRv2 的 last_stage
        num_convs: Sequence[Sequence[int]],  # 新增：SVTRv2 的 num_convs
        kernel_sizes: Sequence[Sequence[int]],  # 新增：SVTRv2 的 kernel_sizes

        CCDecoder_num_layers: int,
        CCDecoder_num_heads: int,
        CCDecoder_mlp_ratio: int,
        num_conv_layers: int ,  # 新增：卷积层数
        conv_kernel_size: int ,  # 新增：卷积核大小

        train_stage: str,  # 新增：训练阶段
    ) -> None:
        super().__init__()

        self.max_label_length = max_label_length
        self.decode_ar = decode_ar
        self.train_stage = train_stage

        # SVTRv2LNConvTwo33编码器
        self.encoder = SVTRv2LNConvTwo33(
            max_sz=img_size,
            in_channels=3,
            depths=depths,
            dims=dims,
            mixer=mixer,
            use_pos_embed=use_pos_embed,
            sub_k=sub_k,
            num_heads=num_heads,
            mlp_ratio=enc_mlp_ratio,
            qkv_bias=True,
            qk_scale=None,
            drop_rate=dropout,
            attn_drop_rate=0.0,
            drop_path_rate=0.1,
            norm_layer=nn.LayerNorm,
            act=nn.GELU,
            last_stage=last_stage,
            feat2d=False,
            eps=1e-6,
            num_convs=num_convs,
            kernel_sizes=kernel_sizes,
            pope_bias=False,
        )
        
        # PLMDecoder解码器
        decoder_layer = DecoderLayer(embed_dim, dec_num_heads, embed_dim * dec_mlp_ratio, dropout)
        self.decoder = Decoder(decoder_layer, num_layers=dec_depth, norm=nn.LayerNorm(embed_dim))
        self.head = nn.Linear(embed_dim, num_tokens - 2)
        self.text_embed = TokenEmbedding(num_tokens, embed_dim)
        self.pos_queries = nn.Parameter(torch.Tensor(1, max_label_length + 1, embed_dim))
        self.dropout = nn.Dropout(p=dropout)

        # CCDecoder Decoder
        self.CCDecoder_decoder = CCDecoder(
            num_tokens=num_tokens,
            max_label_length=max_label_length,
            embed_dim=embed_dim,
            num_hidden_layers=CCDecoder_num_layers,
            num_attention_heads=CCDecoder_num_heads,
            mlp_ratio=CCDecoder_mlp_ratio,
            dropout=dropout,
            num_conv_layers=num_conv_layers,
            conv_kernel_size=conv_kernel_size,
        )

        # Fusion Module
        self.fusion_module = FusionModule(
            embed_dim=embed_dim,
            num_tokens=num_tokens,
            dropout=dropout,
        )

        # 初始化
        self.encoder.apply(self.encoder._init_weights)
        named_apply(partial(init_weights, exclude=['encoder']), self)
        nn.init.trunc_normal_(self.pos_queries, std=0.02)

        # 设置训练阶段的冻结逻辑
        self._set_trainable_parameters()

    def _set_trainable_parameters(self):
        # 冻结所有参数
        for param in self.parameters():
            param.requires_grad = False

        if self.train_stage == 'stage1':
            # 解冻编码器和PLMDecpder相关模块
            for module in [self.encoder, self.decoder, self.head, self.text_embed]:
                for param in module.parameters():
                    param.requires_grad = True
            self.pos_queries.requires_grad = True
        elif self.train_stage == 'stage2':
            # 解冻CCDecoder解码器
            for param in self.CCDecoder_decoder.parameters():
                param.requires_grad = True
        elif self.train_stage == 'stage3':
            for module in [self.decoder, self.head, self.text_embed]:
                for param in module.parameters():
                    param.requires_grad = True
            self.pos_queries.requires_grad = True
            for param in self.CCDecoder_decoder.parameters():
                param.requires_grad = True
            
            for param in self.fusion_module.parameters():
                param.requires_grad = True

    @property
    def _device(self) -> torch.device:
        return next(self.head.parameters(recurse=False)).device

    @torch.jit.ignore
    def no_weight_decay(self):
        # 不需要权重衰减的参数
        param_names = {
            'text_embed.embedding.weight',  #嵌入
            'pos_queries',  # PLMDecoder 位置查询
            'CCDecoder_decoder.text_embed.embedding.weight',  # CCDecoder 嵌入
            'CCDecoder_decoder.pos_embed',  # CCDecoder 位置嵌入
            'encoder.pos_embed',  # 编码器位置嵌入
        }
        # 排除所有 nn.LayerNorm 和 nn.BatchNorm2d 的 weight 和 bias
        norm_params = {
            name for name, module in self.named_modules()
            if isinstance(module, (nn.LayerNorm, nn.BatchNorm2d))
            for name in [f'{name}.weight', f'{name}.bias']
        }
        return param_names.union(norm_params)
    
    def encode(self, img: torch.Tensor):
        memory = self.encoder(img)
        return memory

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[Tensor] = None,
        tgt_padding_mask: Optional[Tensor] = None,
        tgt_query: Optional[Tensor] = None,
        tgt_query_mask: Optional[Tensor] = None,
    ):
        N, L = tgt.shape
        # <bos> stands for the null context. We only supply position information for characters after <bos>.
        null_ctx = self.text_embed(tgt[:, :1])
        tgt_emb = self.pos_queries[:, : L - 1] + self.text_embed(tgt[:, 1:])
        tgt_emb = self.dropout(torch.cat([null_ctx, tgt_emb], dim=1))
        if tgt_query is None:
            tgt_query = self.pos_queries[:, :L].expand(N, -1, -1)
        tgt_query = self.dropout(tgt_query)
        out = self.decoder(tgt_query, tgt_emb, memory, tgt_query_mask, tgt_mask, tgt_padding_mask)
        return out

    def forward(self, tokenizer: Tokenizer, images: Tensor, max_length: Optional[int] = None) -> Tensor:
        testing = max_length is None
        max_length = self.max_label_length if max_length is None else min(max_length, self.max_label_length)
        bs = images.shape[0]
        num_steps = max_length + 1
        memory = self.encode(images)
        pos_queries = self.pos_queries[:, :num_steps].expand(bs, -1, -1)

        if self.decode_ar:
            tgt_in = torch.full((bs, num_steps), tokenizer.pad_id, dtype=torch.long, device=self._device)
            tgt_in[:, 0] = tokenizer.bos_id
            logits = []

            # 生成固定的掩码矩阵
            tgt_mask = torch.triu(torch.ones((num_steps, num_steps), dtype=torch.bool, device=self._device), 1)
            query_mask = tgt_mask

            for i in range(num_steps):
                j = i + 1
                # 动态截取掩码，适配当前时间步
                z1 = self.decode(
                    tgt_in[:, :j],
                    memory,
                    tgt_mask=tgt_mask[:j, :j],
                    tgt_query=pos_queries[:, i:j],
                    tgt_query_mask=query_mask[i:j, :j],
                )
                if self.train_stage == 'stage1':
                    p_i = self.head(z1) # 仅取最后一个时间步
                else:  #计算CCDecoder分支的预测
                    tgt_padding_mask = (tgt_in[:, :j] == tokenizer.pad_id) | (tgt_in[:, :j] == tokenizer.eos_id)
                    patch_mask = torch.ones(bs, memory.shape[1], device=self._device, dtype=torch.bool)
                    text_mask = ~tgt_padding_mask
                    attention_mask = torch.cat([patch_mask, text_mask], dim=1)
                    z2 = self.CCDecoder_decoder.decode(
                        memory,
                        tgt_in[:, :j],
                        attention_mask=attention_mask,
                        causal=True,
                        return_logits=False,
                        return_current_step=True
                    )
                    if self.train_stage == 'stage2':
                        p_i = self.CCDecoder_decoder.head(z2)
                    else:  # stage3
                        p_i = self.fusion_module.fuse(z1, z2)

                logits.append(p_i)
                if j < num_steps:
                    preds = p_i.squeeze(1).argmax(-1)
                    tgt_in[:, j] = preds
                    if testing and (tgt_in[:, :j+1] == tokenizer.eos_id).any(dim=-1).all():
                        break

            logits = torch.cat(logits, dim=1)
            if logits.shape[1] < num_steps:
                padding = torch.zeros(bs, num_steps - logits.shape[1], self.head.out_features, device=self._device)
                logits = torch.cat([logits, padding], dim=1)

        return logits
    


    
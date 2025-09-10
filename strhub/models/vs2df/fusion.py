import torch
import torch.nn as nn

class FusionModule(nn.Module):
    def __init__(self, embed_dim: int, num_tokens: int, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.head = nn.Linear(embed_dim, num_tokens - 2)

    def fuse(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        z_fused = z1 + z2
       
        logits = self.head(z_fused)
        return logits
    
    
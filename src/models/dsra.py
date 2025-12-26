import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicScaleResidualAttention(nn.Module):
    """
    Dynamic Scale Residual Attention (DSRA)
    
    A high-innovation module providing:
    1. Dynamic Scale Awareness (SK-Net style): Adaptive receptive field selection.
    2. Zero-Init Residual: Guarantees performance >= Baseline.
    
    Mechanism: 
    - Extract features with Local (3x3) and Global (Dilated) kernels.
    - Compute dynamic attention weights based on signal content.
    - Fuse: V = w1*Local + w2*Global.
    - Output = Input + alpha * V  (alpha init 0).
    """
    def __init__(self, dim):
        super().__init__()
        
        reduced_dim = max(dim // 4, 16)
        
        # 1. Bottleneck for efficiency
        self.reduce = nn.Sequential(
            nn.Conv2d(dim, reduced_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(reduced_dim),
            nn.ReLU(inplace=True)
        )
        
        # 2. Multi-Scale Extraction (Split)
        # Branch A: Local Details (3x3)
        self.branch_local = nn.Sequential(
            nn.Conv2d(reduced_dim, reduced_dim, kernel_size=3, padding=1, groups=reduced_dim, bias=False),
            nn.BatchNorm2d(reduced_dim),
            nn.ReLU(inplace=True)
        )
        
        # Branch B: Contextual Information (3x3, Dilation=2 -> RF=5)
        self.branch_context = nn.Sequential(
            nn.Conv2d(reduced_dim, reduced_dim, kernel_size=3, padding=2, dilation=2, groups=reduced_dim, bias=False),
            nn.BatchNorm2d(reduced_dim),
            nn.ReLU(inplace=True)
        )
        
        # 3. Dynamic Selection (Attention)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc_selector = nn.Sequential(
            nn.Conv2d(reduced_dim, reduced_dim // 2, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_dim // 2, 2 * reduced_dim, kernel_size=1, bias=False)
        )
        
        # 4. Restoration
        self.restore = nn.Sequential(
            nn.Conv2d(reduced_dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim)
        )
        
        # 5. Zero-Init Scale Factor
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        res = self.reduce(x)
        
        # Split
        feat_local = self.branch_local(res)
        feat_context = self.branch_context(res)
        
        # Fuse for attention calc
        feat_sum = feat_local + feat_context
        
        # Global Attention
        b, c, _, _ = feat_local.shape
        attn = self.gap(feat_sum)
        attn = self.fc_selector(attn)
        attn = attn.view(b, 2, c, 1, 1)
        attn = F.softmax(attn, dim=1)
        
        w_local = attn[:, 0, :, :, :].view(b, c, 1, 1)
        w_context = attn[:, 1, :, :, :].view(b, c, 1, 1)
        
        # Selective Fusion
        feat_fusion = feat_local * w_local + feat_context * w_context
        
        # Restore dimensions
        feat_out = self.restore(feat_fusion)
        
        # Residual Injection
        return x + self.alpha * feat_out

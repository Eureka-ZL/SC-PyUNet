import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleResidualRefinement(nn.Module):
    """
    Multi-Scale Residual Refinement (MSRR)
    
    A lightweight, zero-initialized residual module designed to refined feature maps
    without disrupting pre-existing semantic information.
    
    Mechanism: Output = Input + alpha * Refinement(Input)
    Initialization: alpha = 0. This guarantees that at epoch 0, the module is Identity.
    """
    def __init__(self, dim):
        super().__init__()
        
        reduced_dim = max(dim // 4, 16)
        
        # 1. Bottleneck Reduction
        self.reduce = nn.Sequential(
            nn.Conv2d(dim, reduced_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(reduced_dim),
            nn.ReLU(inplace=True)
        )
        
        # 2. Multi-Scale Context Extractor
        # Branch A: Local (Dilation 1)
        self.branch_a = nn.Sequential(
            nn.Conv2d(reduced_dim, reduced_dim, kernel_size=3, padding=1, dilation=1, groups=reduced_dim, bias=False),
            nn.BatchNorm2d(reduced_dim),
            nn.ReLU(inplace=True)
        )
        
        # Branch B: Context (Dilation 3) - slightly larger context
        self.branch_b = nn.Sequential(
            nn.Conv2d(reduced_dim, reduced_dim, kernel_size=3, padding=3, dilation=3, groups=reduced_dim, bias=False),
            nn.BatchNorm2d(reduced_dim),
            nn.ReLU(inplace=True)
        )

        # 3. Restoration
        self.restore = nn.Sequential(
            nn.Conv2d(reduced_dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.Sigmoid() # Range (0, 1) acts as a gate/attention map
        )
        
        # 4. Zero-Init Scale Factor
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        res = self.reduce(x)
        
        # Multi-Scale extraction
        feat_a = self.branch_a(res)
        feat_b = self.branch_b(res)
        
        # Element-wise fusion of scales
        feat = feat_a + feat_b
        
        # Generate refinement map
        refinement = self.restore(feat)
        
        # Calibrate features: Scale feature magnitude by refinement map
        # Note: We apply refinement as a multiplicative mask to original features, OR additive feature.
        # Let's use Additive Feature for true residual nature: 
        # But `restore` ends with Sigmoid, so it looks like attention.
        # Let's adjust: Output = x + alpha * (x * refinement) -> Self-Calibration
        
        out = x + self.alpha * (x * refinement)
        
        return out

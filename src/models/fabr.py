import torch
import torch.nn as nn
import torch.fft
import torch.nn.functional as F

class FrequencyAdaptiveBoundaryRectification(nn.Module):
    """
    Frequency-Adaptive Boundary Rectification (FABR) Module - Optimized V2
    Includes:
    1. Coordinate Attention (Replaces FFT for better spatial localization)
    2. Multi-Scale Boundary Extraction (Parallel dilated convolutions)
    """

    def __init__(self, F_g, F_l, F_int, attn_type='coord'):
        super().__init__()
        F_int = max(F_int, 32)
        self.F_int = F_int
        self.attn_type = attn_type

        # Align g to x dimensions
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1),
            nn.GroupNorm(8, F_int),
            nn.ReLU(inplace=True),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1),
            nn.GroupNorm(8, F_int),
            nn.ReLU(inplace=True),
        )

        # 1. Spatial Interaction Branch
        self.spatial_interaction = nn.Sequential(
            nn.Conv2d(F_int, F_int, kernel_size=7, padding=3, groups=F_int),
            nn.GroupNorm(8, F_int),
            nn.Conv2d(F_int, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        # 2. Attention Branch (Coordinate vs SE)
        if self.attn_type == 'coord':
            # Coordinate Attention (Ours)
            self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
            self.pool_w = nn.AdaptiveAvgPool2d((1, None))

            self.ca_conv = nn.Conv2d(F_int, F_int // 8, kernel_size=1)
            self.ca_bn = nn.BatchNorm2d(F_int // 8)
            self.ca_act = nn.Hardswish()

            self.conv_h = nn.Conv2d(F_int // 8, F_int, kernel_size=1)
            self.conv_w = nn.Conv2d(F_int // 8, F_int, kernel_size=1)
            self.ca_sigmoid = nn.Sigmoid()
        elif self.attn_type == 'se':
            # SE-Block (Common spatial-agnostic attention)
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Sequential(
                nn.Conv2d(F_int, F_int // 4, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(F_int // 4, F_int, 1, bias=False),
                nn.Sigmoid()
            )

        # 3. Multi-Scale Boundary Difference Branch
        self.boundary_scale1 = nn.Sequential(
            nn.Conv2d(
                F_int, F_int, kernel_size=3, padding=1, dilation=1, groups=F_int, bias=False
            ),
            nn.GroupNorm(8, F_int),
            nn.ReLU(inplace=True),
        )
        self.boundary_scale2 = nn.Sequential(
            nn.Conv2d(
                F_int, F_int, kernel_size=3, padding=2, dilation=2, groups=F_int, bias=False
            ),
            nn.GroupNorm(8, F_int),
            nn.ReLU(inplace=True),
        )
        self.boundary_scale3 = nn.Sequential(
            nn.Conv2d(
                F_int, F_int, kernel_size=3, padding=3, dilation=3, groups=F_int, bias=False
            ),
            nn.GroupNorm(8, F_int),
            nn.ReLU(inplace=True),
        )

        self.boundary_fusion = nn.Conv2d(F_int * 3, F_int, 1)

        # Final Fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(F_int * 2 + F_l, F_l, kernel_size=1),
            nn.GroupNorm(8, F_l),
            nn.ReLU(inplace=True),
        )

    def forward(self, g, x):
        # Project vectors
        g1 = self.W_g(g)
        x1 = self.W_x(x)

        if g1.shape[-2:] != x1.shape[-2:]:
            g1 = F.interpolate(
                g1, size=x1.shape[-2:], mode="bilinear", align_corners=True
            )

        # Joint feature
        joint_feat = g1 + x1

        # Branch 1: Spatial Interaction
        spatial_att = self.spatial_interaction(joint_feat)
        x_spatial = x * spatial_att

        # Branch 2: Attention
        if self.attn_type == 'coord':
            B, C, H, W = x1.shape
            # Pooling
            x_h = self.pool_h(joint_feat)  # (B, C, H, 1)
            x_w = self.pool_w(joint_feat).permute(0, 1, 3, 2)  # (B, C, W, 1)

            # Concat and transform
            y = torch.cat([x_h, x_w], dim=2)
            y = self.ca_conv(y)
            y = self.ca_bn(y)
            y = self.ca_act(y)

            # Split
            x_h, x_w = torch.split(y, [H, W], dim=2)
            x_w = x_w.permute(0, 1, 3, 2)

            # Re-weight
            a_h = self.ca_sigmoid(self.conv_h(x_h))
            a_w = self.ca_sigmoid(self.conv_w(x_w))

            x_att = x1 * a_h * a_w
        elif self.attn_type == 'se':
            y = self.avg_pool(joint_feat)
            y = self.fc(y)
            x_att = x1 * y
        else:
            # Fallback or Identity (for ablation)
            x_att = x1

        # Branch 3: Multi-Scale Boundary Difference
        b1 = self.boundary_scale1(x1)
        b2 = self.boundary_scale2(x1)
        b3 = self.boundary_scale3(x1)
        x_boundary = self.boundary_fusion(torch.cat([b1, b2, b3], dim=1))

        # Combine
        combined = torch.cat([x_spatial, x_att, x_boundary], dim=1)

        out = self.fusion(combined)

        return out

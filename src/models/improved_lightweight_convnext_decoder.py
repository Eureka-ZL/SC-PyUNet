import torch
import torch.nn as nn
import torch.nn.functional as F
from .fabr import FrequencyAdaptiveBoundaryRectification


class IdentityGate(nn.Module):
    """Fallback gate that passes the skip connection through unchanged."""
    def __init__(self):
        super().__init__()
    def forward(self, g, x):
        return x

class EfficientLayerNorm(nn.Module):
    """轻量化LayerNorm，使用GroupNorm替代"""

    def __init__(self, dim, num_groups=8):
        super().__init__()
        self.norm = nn.GroupNorm(min(num_groups, dim), dim)

    def forward(self, x):
        return self.norm(x)


class EfficientGRN(nn.Module):
    """轻量化Global Response Normalization - 保留但简化"""

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x):
        # 使用更高效的范数计算
        Gx = torch.norm(x, p=2, dim=(2, 3), keepdim=True)
        Nx = Gx / (Gx.mean(dim=1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x


class ImprovedLightweightConvNextBlock(nn.Module):
    """改进的轻量化ConvNeXt块 - 平衡精度和效率"""

    def __init__(self, dim, expansion_ratio=4.0):  # 增加expansion ratio to 4.0 (Standard)
        super().__init__()
        # 使用5x5深度卷积，但采用分解策略减少计算量
        self.dwconv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
        )  # 两个3x3等效于5x5，但参数更少

        self.norm = EfficientLayerNorm(dim)

        # 适中的中间层通道数
        hidden_dim = int(dim * expansion_ratio)
        self.pwconv1 = nn.Conv2d(dim, hidden_dim, 1)
        self.act = nn.GELU()  # 保持GELU以提高精度

        # 保留简化的GRN
        self.grn = EfficientGRN(hidden_dim)
        self.pwconv2 = nn.Conv2d(hidden_dim, dim, 1)

        # 可学习的缩放参数
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        return input + self.gamma * x


class ImprovedMultiScaleAttention(nn.Module):
    """改进的多尺度注意力模块 - 增加尺度但保持轻量"""

    def __init__(self, dim):
        super().__init__()
        # 使用两个尺度的卷积，平衡精度和效率
        self.scale_convs = nn.ModuleList(
            [
                nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
                nn.Conv2d(dim, dim, kernel_size=3, padding=2, dilation=2, groups=dim),
            ]
        )

        # 特征融合
        self.fusion = nn.Sequential(
            nn.Conv2d(dim * 3, dim, 1),  # 原始+2个尺度
            EfficientLayerNorm(dim),
            nn.GELU(),  # 保持GELU
        )

        # 改进的通道注意力
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, max(dim // 4, 16), 1),  # 减少压缩比 (Keep more info)
            nn.GELU(),
            nn.Conv2d(max(dim // 4, 16), dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # 多尺度特征
        scale_feats = [conv(x) for conv in self.scale_convs]

        # 融合特征
        fused = self.fusion(torch.cat([x] + scale_feats, dim=1))

        # 应用通道注意力
        att = self.channel_att(fused)
        return fused * att


class ImprovedUpSampleBlock(nn.Module):
    """改进的上采样块 - 平衡精度和效率"""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        # 混合上采样策略：转置卷积用于粗糙上采样，双线性插值用于精细调整
        self.coarse_up = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )

        # 通道调整
        self.conv_adjust = nn.Conv2d(out_channels * 2, out_channels, 1)

        # 改进的多尺度注意力
        self.multiscale_att = ImprovedMultiScaleAttention(out_channels)

        # 使用一个轻量化ConvNeXt块进行特征精炼
        self.conv_block = ImprovedLightweightConvNextBlock(out_channels)

    def forward(self, x1, x2):
        # 粗糙上采样
        x1 = self.coarse_up(x1)

        # 精确尺寸对齐
        if x1.shape[-2:] != x2.shape[-2:]:
            x1 = F.interpolate(
                x1, size=x2.shape[-2:], mode="bilinear", align_corners=True
            )

        # 特征拼接和调整
        x = torch.cat([x2, x1], dim=1)
        x = self.conv_adjust(x)

        # 多尺度注意力
        x = self.multiscale_att(x)

        # 特征精炼
        x = self.conv_block(x)

        return x


class ImprovedAttentionGate(nn.Module):
    """改进的轻量化注意力门控模块"""

    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        # 适中的中间特征维度
        F_int = max(F_int, 32)  # 增加最小维度

        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            EfficientLayerNorm(F_int),
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            EfficientLayerNorm(F_int),
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        # 对门控信号进行变换
        g1 = self.W_g(g)

        # 对输入信号进行变换
        x1 = self.W_x(x)

        # 尺寸对齐
        if g1.shape[-2:] != x1.shape[-2:]:
            g1 = F.interpolate(
                g1, size=x1.shape[-2:], mode="bilinear", align_corners=True
            )

        # 特征融合和注意力计算
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)

        return x * psi


class ImprovedLightweightConvNeXtDecoder(nn.Module):
    """改进的轻量化ConvNeXt解码器 - 平衡精度和效率"""

    def __init__(self, dims, drop_path_rate=0.0, ablation_config=None):
        super().__init__()
        self.dims = dims
        self.num_layers = len(dims)
        
        if ablation_config is None:
            ablation_config = {}
        use_fabr = ablation_config.get('use_fabr', True)
        fabr_type = ablation_config.get('fabr_type', 'coord')

        # 改进的上采样块
        self.upsample_blocks = nn.ModuleList()
        for i in range(self.num_layers - 1):
            self.upsample_blocks.append(ImprovedUpSampleBlock(dims[i], dims[i + 1]))

        # 改进的注意力门控
        self.attention_gates = nn.ModuleList()
        for i in range(self.num_layers - 1):
            if use_fabr:
                self.attention_gates.append(
                    FrequencyAdaptiveBoundaryRectification(dims[i], dims[i + 1], dims[i + 1] // 4, attn_type=fabr_type)
                )
            else:
                self.attention_gates.append(IdentityGate())

        # 最终特征精炼
        self.final_conv = nn.Sequential(
            ImprovedLightweightConvNextBlock(dims[-1]),
            nn.Conv2d(dims[-1], dims[-1], 3, padding=1),
            EfficientLayerNorm(dims[-1]),
            nn.GELU(),
        )

    def forward(self, features):
        # features是从高分辨率到低分辨率的特征列表
        x = features[-1]  # 从最深层特征开始

        # 逐层上采样和特征融合
        for i in range(self.num_layers - 1):
            # 注意力门控
            skip_feat = self.attention_gates[i](x, features[-(i + 2)])

            # 上采样和特征融合
            x = self.upsample_blocks[i](x, skip_feat)

        # 最终特征精炼
        x = self.final_conv(x)

        return x

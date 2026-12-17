import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

class ConvBlock(nn.Module):
    """Convolutional block: two convs each followed by norm and ReLU."""
    def __init__(self, in_ch: int, out_ch: int, spatial_dims: int = 3):
        super().__init__()
        if spatial_dims == 3:
            Conv = nn.Conv3d
            Norm = nn.InstanceNorm3d
        else:
            Conv = nn.Conv2d
            Norm = nn.InstanceNorm2d
        self.block = nn.Sequential(
            Conv(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            Norm(out_ch),
            nn.ReLU(inplace=True),
            Conv(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            Norm(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class AttentionBlock(nn.Module):
    """Attention gate used in Attention U-Net."""
    def __init__(self, F_g: int, F_l: int, F_int: int, spatial_dims: int = 3):
        super().__init__()
        if spatial_dims == 3:
            Conv = nn.Conv3d
            Norm = nn.BatchNorm3d
        else:
            Conv = nn.Conv2d
            Norm = nn.BatchNorm2d
        self.W_g = Conv(F_g, F_int, kernel_size=1, bias=True)
        self.W_x = Conv(F_l, F_int, kernel_size=1, bias=True)
        self.psi = Conv(F_int, 1, kernel_size=1, bias=True)
        self.norm = Norm(F_int)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.norm(psi)
        psi = self.psi(psi)
        psi = self.sigmoid(psi)
        return x * psi

class UpBlock(nn.Module):
    """Upsampling block with attention and skip connection."""
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, spatial_dims: int = 3, upsample_mode: str = "transpose"):
        super().__init__()
        if spatial_dims == 3:
            Conv = nn.Conv3d
            ConvT = nn.ConvTranspose3d
        else:
            Conv = nn.Conv2d
            ConvT = nn.ConvTranspose2d
        if upsample_mode == "transpose":
            self.up = ConvT(in_ch, out_ch, kernel_size=2, stride=2)
        else:
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                Conv(in_ch, out_ch, kernel_size=1)
            )
        self.att = AttentionBlock(out_ch, skip_ch, out_ch // 2, spatial_dims)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch, spatial_dims)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # pad if necessary
        diff = [s1 - s2 for s1, s2 in zip(skip.shape[2:], x.shape[2:])]
        if any(d > 0 for d in diff):
            pad = []
            for d in reversed(diff):
                pad.extend([d // 2, d - d // 2])
            x = F.pad(x, pad)
        skip = self.att(x, skip)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

class AttentionUNetGeneratorWithFeatureExtraction(nn.Module):
    """Attention U-Net generator with feature extraction for contrastive loss."""
    def __init__(
        self,
        input_channels: int = 1,
        output_channels: int = 1,
        n_features: int = 64,
        spatial_dims: int = 3,
        upsample_mode: str = "transpose",
    ) -> None:
        super().__init__()
        self.spatial_dims = spatial_dims

        Pool = nn.MaxPool3d if spatial_dims == 3 else nn.MaxPool2d

        self.enc1 = ConvBlock(input_channels, n_features, spatial_dims)
        self.pool1 = Pool(2)
        self.enc2 = ConvBlock(n_features, n_features * 2, spatial_dims)
        self.pool2 = Pool(2)
        self.enc3 = ConvBlock(n_features * 2, n_features * 4, spatial_dims)
        self.pool3 = Pool(2)
        self.enc4 = ConvBlock(n_features * 4, n_features * 8, spatial_dims)
        self.pool4 = Pool(2)
        self.bottleneck = ConvBlock(n_features * 8, n_features * 16, spatial_dims)

        self.up4 = UpBlock(n_features * 16, n_features * 8, n_features * 8, spatial_dims, upsample_mode)
        self.up3 = UpBlock(n_features * 8, n_features * 4, n_features * 4, spatial_dims, upsample_mode)
        self.up2 = UpBlock(n_features * 4, n_features * 2, n_features * 2, spatial_dims, upsample_mode)
        self.up1 = UpBlock(n_features * 2, n_features, n_features, spatial_dims, upsample_mode)

        if spatial_dims == 3:
            self.final_conv = nn.Conv3d(n_features, output_channels, kernel_size=1)
        else:
            self.final_conv = nn.Conv2d(n_features, output_channels, kernel_size=1)
        self.tanh = nn.Tanh()
        
        # Define key layer positions for feature extraction
        # Maps logical layer indices to encoder feature positions
        self.key_layers = self._identify_key_layers()

    def _identify_key_layers(self):
        """
        Identify key layers for feature extraction based on the U-Net architecture.
        
        Returns:
            dict: Mapping of logical layer indices to encoder feature indices
                 0: enc1 features (after first encoder block)
                 1: enc2 features (after second encoder block) 
                 2: enc3 features (after third encoder block)
                 3: enc4 features (after fourth encoder block)
                 4: bottleneck features (after bottleneck block)
        """
        return {
            0: 0,  # enc1 features
            1: 1,  # enc2 features
            2: 2,  # enc3 features
            3: 3,  # enc4 features
            4: 4,  # bottleneck features
        }

    def forward(self, x: torch.Tensor, layers: Optional[List[int]] = None):
        """
        Forward pass with optional feature extraction.
        
        Args:
            x: Input tensor
            layers: List of layer indices to extract features from (for contrastive learning)
                   Valid indices: 0-4 corresponding to enc1, enc2, enc3, enc4, bottleneck
            
        Returns:
            If layers is None: Final output tensor
            If layers is provided: Tuple of (final_output, extracted_features)
        """
        feats = []
        x1 = self.enc1(x); feats.append(x1)
        x2 = self.enc2(self.pool1(x1)); feats.append(x2)
        x3 = self.enc3(self.pool2(x2)); feats.append(x3)
        x4 = self.enc4(self.pool3(x3)); feats.append(x4)
        x5 = self.bottleneck(self.pool4(x4)); feats.append(x5)

        d4 = self.up4(x5, x4)
        d3 = self.up3(d4, x3)
        d2 = self.up2(d3, x2)
        d1 = self.up1(d2, x1)

        out = self.final_conv(d1)
        out = self.tanh(out)
        
        if layers is None:
            return out
        
        # Extract features from specified layers using key_layers mapping
        selected = []
        for layer_idx in layers:
            if layer_idx in self.key_layers:
                feat_idx = self.key_layers[layer_idx]
                if feat_idx < len(feats):
                    selected.append(feats[feat_idx])
                else:
                    raise IndexError(f"Feature index {feat_idx} out of range. Available features: 0-{len(feats)-1}")
            else:
                raise ValueError(f"Invalid layer index {layer_idx}. Valid indices: {list(self.key_layers.keys())}")
        
        return out, selected

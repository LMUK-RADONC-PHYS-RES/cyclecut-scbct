import torch
import torch.nn as nn
from typing import Tuple, Union

class ResidualBlock(nn.Module):
    """
    3D Residual Block with skip connection as shown in the architecture diagram.
    Uses Instance Normalization and ReLU activation.
    """
    
    def __init__(self, channels, spatial_dims=3):
        super(ResidualBlock, self).__init__()
        
        if spatial_dims == 2:
            ConvLayer = nn.Conv2d
            NormLayer = nn.InstanceNorm2d
        elif spatial_dims == 3:
            ConvLayer = nn.Conv3d
            NormLayer = nn.InstanceNorm3d
        else:
            raise ValueError("spatial_dims must be 2 or 3")
        
        self.conv1 = ConvLayer(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm1 = NormLayer(channels)
        self.conv2 = ConvLayer(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = NormLayer(channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        
        # Skip connection
        out += residual
        out = self.relu(out)
        
        return out


IntOrPair = Union[int, Tuple[int, int]]
IntOrTriple = Union[int, Tuple[int, int, int]]

def _to_2tuple(r: IntOrPair) -> Tuple[int, int]:
    if isinstance(r, int):
        return (r, r)
    ry, rx = r
    assert ry >= 1 and rx >= 1
    return int(ry), int(rx)

def _to_3tuple(r: IntOrTriple) -> Tuple[int, int, int]:
    if isinstance(r, int):
        return (r, r, r)
    rz, ry, rx = r
    assert rz >= 1 and ry >= 1 and rx >= 1
    return int(rz), int(ry), int(rx)

def pixel_shuffle_2d(x: torch.Tensor, r: Tuple[int, int]) -> torch.Tensor:
    """Generalized 2D shuffle supporting anisotropic (ry, rx)."""
    N, Cmul, H, W = x.shape
    ry, rx = r
    r2 = ry * rx
    assert Cmul % r2 == 0, f"channels ({Cmul}) not divisible by ry*rx ({r2})"
    C = Cmul // r2
    x = x.view(N, C, ry, rx, H, W)              # (N,C,ry,rx,H,W)
    x = x.permute(0, 1, 4, 2, 5, 3).contiguous()# (N,C,H,ry,W,rx)
    x = x.view(N, C, H * ry, W * rx)
    return x

def voxel_shuffle_3d(x: torch.Tensor, r: Tuple[int, int, int]) -> torch.Tensor:
    """3D generalization (depth, height, width)."""
    N, Cmul, D, H, W = x.shape
    rz, ry, rx = r
    r3 = rz * ry * rx
    assert Cmul % r3 == 0, f"channels ({Cmul}) not divisible by rz*ry*rx ({r3})"
    C = Cmul // r3
    x = x.view(N, C, rz, ry, rx, D, H, W)                     # (N,C,rz,ry,rx,D,H,W)
    x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()        # (N,C,D,rz,H,ry,W,rx)
    x = x.view(N, C, D * rz, H * ry, W * rx)
    return x


class UpsampleConvBlock(nn.Module):
    """Upsampling block supporting transpose / interpolation / shuffle (2D or 3D)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale_factor: Union[int, Tuple[int, int], Tuple[int, int, int]] = 2,
        spatial_dims: int = 3,
        kernel_size: int = 3,
        upsample_mode: str = "transpose",  # {"transpose","interpolate","shuffle"}
    ):
        super().__init__()

        assert spatial_dims in (2, 3), "spatial_dims must be 2 or 3"
        assert upsample_mode in {"transpose", "interpolate", "shuffle"}

        if spatial_dims == 2:
            ConvLayer = nn.Conv2d
            ConvTranspose = nn.ConvTranspose2d
            NormLayer = nn.InstanceNorm2d
            pad = kernel_size // 2
            ry, rx = _to_2tuple(scale_factor)
            rprod = ry * rx
        else:
            ConvLayer = nn.Conv3d
            ConvTranspose = nn.ConvTranspose3d
            NormLayer = nn.InstanceNorm3d
            pad = kernel_size // 2
            rz, ry, rx = _to_3tuple(scale_factor)
            rprod = rz * ry * rx

        if upsample_mode == "transpose":
            # keep your original settings
            layers = [
                ConvTranspose(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=scale_factor if isinstance(scale_factor, int) else scale_factor,
                    padding=1,
                    output_padding=(scale_factor - 1) if isinstance(scale_factor, int)
                                   else tuple(s - 1 for s in scale_factor),
                    bias=False,
                ),
                NormLayer(out_channels),
                nn.ReLU(inplace=True),
            ]

        elif upsample_mode == "interpolate":
            # upsample -> conv
            upsample_kwargs = dict(scale_factor=scale_factor, mode="nearest")  # nearest keeps it simple
            layers = [
                nn.Upsample(**upsample_kwargs),
                ConvLayer(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=pad,
                    bias=False,
                ),
                NormLayer(out_channels),
                nn.ReLU(inplace=True),
            ]

        elif upsample_mode == "shuffle":
            # conv (to out_channels * r^d) -> shuffle -> norm -> relu
            pre = [
                ConvLayer(
                    in_channels,
                    out_channels * rprod,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=pad,
                    bias=False,
                )
            ]

            if spatial_dims == 2:
                # use nn.PixelShuffle only for isotropic scale; otherwise use custom
                if isinstance(scale_factor, int):
                    shuffle = nn.PixelShuffle(scale_factor)
                else:
                    shuffle = nn.Module()  # placeholder to keep type checkers happy

                    class _Aniso2DShuffle(nn.Module):
                        def __init__(self, ry, rx): super().__init__(); self.ry, self.rx = ry, rx
                        def forward(self, x): return pixel_shuffle_2d(x, (self.ry, self.rx))
                    ry_, rx_ = _to_2tuple(scale_factor)
                    shuffle = _Aniso2DShuffle(ry_, rx_)
                layers = pre + [shuffle, NormLayer(out_channels), nn.ReLU(inplace=True)]
            else:
                class _VoxelShuffle(nn.Module):
                    def __init__(self, rz, ry, rx): super().__init__(); self.rz, self.ry, self.rx = rz, ry, rx
                    def forward(self, x): return voxel_shuffle_3d(x, (self.rz, self.ry, self.rx))
                rz_, ry_, rx_ = _to_3tuple(scale_factor)
                layers = pre + [_VoxelShuffle(rz_, ry_, rx_), NormLayer(out_channels), nn.ReLU(inplace=True)]

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)




class ResNetGenerator(nn.Module):
    """
    3D ResNet Generator for medical image synthesis with 9 residual blocks.
    Based on the architecture shown in the provided figure.

    Architecture:
    - Initial convolution layer
    - Downsampling layers (encoder)
    - 9 Residual blocks
    - Upsampling layers (decoder)
    - Final convolution layer with Tanh activation
    """

    def __init__(
        self,
        input_channels=1,
        output_channels=1,
        n_features=64,
        n_blocks=9,
        spatial_dims=3,
        upsample_mode="transpose",
    ):
        """
        Args:
            input_channels (int): Number of input channels (typically 1 for medical images)
            output_channels (int): Number of output channels (typically 1 for medical images)
            n_features (int): Number of generator features in the first layer
            n_blocks (int): Number of residual blocks (default: 9)
            spatial_dims (int): 2 for 2D images, 3 for 3D volumes
        """
        super(ResNetGenerator, self).__init__()
        
        self.spatial_dims = spatial_dims
        self.upsample_mode = upsample_mode

        if spatial_dims == 2:
            ConvLayer = nn.Conv2d
            NormLayer = nn.InstanceNorm2d
        elif spatial_dims == 3:
            ConvLayer = nn.Conv3d
            NormLayer = nn.InstanceNorm3d
        else:
            raise ValueError("spatial_dims must be 2 or 3")
        
        # Initial convolution layer
        layers = [
            nn.ReflectionPad3d(3) if spatial_dims == 3 else nn.ReflectionPad2d(3),
            ConvLayer(input_channels, n_features, kernel_size=7, stride=1, padding=0, bias=False),
            NormLayer(n_features),
            nn.ReLU(inplace=True)
        ]
        
        # Downsampling layers (encoder)
        # First downsampling layer
        layers += [
            ConvLayer(n_features, n_features * 2, kernel_size=3, stride=2, padding=1, bias=False),
            NormLayer(n_features * 2),
            nn.ReLU(inplace=True)
        ]
        
        # Second downsampling layer
        layers += [
            ConvLayer(n_features * 2, n_features * 4, kernel_size=3, stride=2, padding=1, bias=False),
            NormLayer(n_features * 4),
            nn.ReLU(inplace=True)
        ]
        
        # Residual blocks
        for i in range(n_blocks):
            layers += [ResidualBlock(n_features * 4, spatial_dims)]
        
        # Upsampling layers (decoder)
        # First upsampling layer
        layers += [
            UpsampleConvBlock(
                n_features * 4,
                n_features * 2,
                scale_factor=2,
                spatial_dims=spatial_dims,
                upsample_mode=self.upsample_mode,
            ),
        ]
        # Second upsampling layer
        layers += [
            UpsampleConvBlock(
                n_features * 2,
                n_features,
                scale_factor=2,
                spatial_dims=spatial_dims,
                upsample_mode=self.upsample_mode,
            ),
        ]
        
        # Final convolution layer
        layers += [
            nn.ReflectionPad3d(3) if spatial_dims == 3 else nn.ReflectionPad2d(3),
            ConvLayer(n_features, output_channels, kernel_size=7, stride=1, padding=0),
            nn.Tanh()
        ]
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x)


class ResNetGeneratorWithFeatureExtraction(ResNetGenerator):
    """
    ResNet Generator with feature extraction capability for contrastive learning.
    This version allows extracting intermediate features from specified layers
    for use in CycleCUT's contrastive loss.
    """

    def __init__(
        self,
        input_channels=1,
        output_channels=1,
        n_features=64,
        n_blocks=9,
        spatial_dims=3,
        upsample_mode="transpose",
    ):
        super().__init__(
            input_channels,
            output_channels,
            n_features,
            n_blocks,
            spatial_dims,
            upsample_mode,
        )
        
        # Define key layer positions for feature extraction
        # Map logical layer indices to actual model layer indices
        self.key_layers = self._identify_key_layers()
    
    def _identify_key_layers(self):
        """Identify key layers for feature extraction based on the architecture."""
        key_layers = [1,4,7,10,14]
        return key_layers
    
    def forward(self, x, layers=None):
        """
        Forward pass with optional feature extraction.
        
        Args:
            x: Input tensor
            layers: List of layer indices to extract features from (for contrastive learning)
            
        Returns:
            If layers is None: Final output tensor
            If layers is provided: Tuple of (final_output, extracted_features)
        """
        if layers is None:
            return self.model(x)
        
        # Extract features from specified layers
        features = []
        current_x = x
        
        for i, layer in enumerate(self.model):
            current_x = layer(current_x)
            # Check if this layer index should have features extracted
            if i in layers:
                features.append(current_x)
                
        
        return current_x, features

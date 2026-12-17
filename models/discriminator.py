import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchGANDiscriminator(nn.Module):
    """
    PatchGAN Discriminator for medical image synthesis.
    This discriminator outputs a patch-wise classification instead of a single value.
    """
    
    def __init__(self, input_channels=1, ndf=64, n_layers=3, spatial_dims=3):
        """
        Args:
            input_channels (int): Number of input channels (typically 1 for medical images)
            ndf (int): Number of discriminator features in the first layer
            n_layers (int): Number of layers in the discriminator
            spatial_dims (int): 2 for 2D images, 3 for 3D volumes
        """
        super(PatchGANDiscriminator, self).__init__()
        
        self.spatial_dims = spatial_dims
        
        if spatial_dims == 2:
            ConvLayer = nn.Conv2d
            NormLayer = nn.BatchNorm2d
        elif spatial_dims == 3:
            ConvLayer = nn.Conv3d
            NormLayer = nn.BatchNorm3d
        else:
            raise ValueError("spatial_dims must be 2 or 3")
        
        # Build the discriminator layers
        layers = []
        
        # First layer (no normalization)
        layers.append(ConvLayer(input_channels, ndf, kernel_size=4, stride=2, padding=1))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Intermediate layers
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            layers.append(ConvLayer(ndf * nf_mult_prev, ndf * nf_mult, 
                                  kernel_size=4, stride=2, padding=1))
            layers.append(NormLayer(ndf * nf_mult))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Last layer before output
        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        layers.append(ConvLayer(ndf * nf_mult_prev, ndf * nf_mult, 
                              kernel_size=4, stride=1, padding=1))
        layers.append(NormLayer(ndf * nf_mult))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Output layer
        layers.append(ConvLayer(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Forward pass of the discriminator.
        
        Args:
            x (torch.Tensor): Input tensor
            
        Returns:
            torch.Tensor: Discriminator output (patch predictions)
        """
        return self.model(x)


class SpectralNormDiscriminator(nn.Module):
    """
    Discriminator with Spectral Normalization for more stable training.
    """
    
    def __init__(self, input_channels=1, ndf=64, n_layers=3, spatial_dims=3):
        super(SpectralNormDiscriminator, self).__init__()
        
        self.spatial_dims = spatial_dims
        
        if spatial_dims == 2:
            ConvLayer = nn.Conv2d
        elif spatial_dims == 3:
            ConvLayer = nn.Conv3d
        else:
            raise ValueError("spatial_dims must be 2 or 3")
        
        # Build the discriminator with spectral normalization
        layers = []
        
        # First layer
        layers.append(nn.utils.spectral_norm(
            ConvLayer(input_channels, ndf, kernel_size=4, stride=2, padding=1)
        ))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Intermediate layers
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            layers.append(nn.utils.spectral_norm(
                ConvLayer(ndf * nf_mult_prev, ndf * nf_mult, 
                         kernel_size=4, stride=2, padding=1)
            ))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Last layer before output
        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        layers.append(nn.utils.spectral_norm(
            ConvLayer(ndf * nf_mult_prev, ndf * nf_mult, 
                     kernel_size=4, stride=1, padding=1)
        ))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Output layer
        layers.append(nn.utils.spectral_norm(
            ConvLayer(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1)
        ))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x)


class MultiScaleDiscriminator(nn.Module):
    """
    Multi-scale discriminator that operates on different scales of the input image.
    """
    
    def __init__(self, input_channels=1, ndf=64, n_layers=3, spatial_dims=3, num_scales=3):
        super(MultiScaleDiscriminator, self).__init__()
        
        self.num_scales = num_scales
        self.spatial_dims = spatial_dims
        
        # Create discriminators for different scales
        self.discriminators = nn.ModuleList()
        for i in range(num_scales):
            self.discriminators.append(
                PatchGANDiscriminator(input_channels, ndf, n_layers, spatial_dims)
            )
        
        # Downsampling for different scales
        if spatial_dims == 2:
            self.downsample = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        else:
            self.downsample = nn.AvgPool3d(kernel_size=3, stride=2, padding=1)
    
    def forward(self, x):
        """
        Forward pass through multiple scales.
        
        Returns:
            List of discriminator outputs for each scale
        """
        results = []
        current_input = x
        
        for i, discriminator in enumerate(self.discriminators):
            # Check if input is large enough for the discriminator
            min_size = 16  # Minimum size required for discriminator
            if self.spatial_dims == 2:
                if current_input.shape[2] >= min_size and current_input.shape[3] >= min_size:
                    results.append(discriminator(current_input))
                else:
                    break  # Stop if input is too small
            else:  # 3D
                if (current_input.shape[2] >= min_size and 
                    current_input.shape[3] >= min_size and 
                    current_input.shape[4] >= min_size):
                    results.append(discriminator(current_input))
                else:
                    break  # Stop if input is too small
            
            if i < self.num_scales - 1:  # Don't downsample for the last scale
                current_input = self.downsample(current_input)
        
        return results

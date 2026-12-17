import torch
import torch.nn as nn
from typing import List, Optional, Sequence

from .swin_unetr import SwinUNETR

class SwinUNETRGeneratorWithFeatureExtraction(nn.Module):
    """SwinUNETR generator with optional feature extraction for contrastive learning."""

    def __init__(
        self,
        img_size: Sequence[int] | int,
        in_channels: int = 1,
        out_channels: int = 1,
        feature_size: int = 48,
        spatial_dims: int = 3,
    ) -> None:
        super().__init__()
        self.swin_unetr = SwinUNETR(
            img_size=img_size,
            in_channels=in_channels,
            out_channels=out_channels,
            feature_size=feature_size,
            spatial_dims=spatial_dims,
        )
        
        # Define key layer positions for feature extraction
        self.key_layers = self._identify_key_layers()

    def _identify_key_layers(self):
        """
        Identify key layers for feature extraction based on the SwinUNETR architecture.
        
        Returns:
            dict: Mapping of logical layer indices to encoder feature indices
                 0: enc0 features (encoder1 output)
                 1: enc1 features (encoder2 output) 
                 2: enc2 features (encoder3 output)
                 3: enc3 features (encoder4 output)
                 4: dec4 features (encoder10 output - bottleneck)
        """
        return {
            0: 0,  # enc0 features (encoder1)
            1: 1,  # enc1 features (encoder2)
            2: 2,  # enc2 features (encoder3)
            3: 3,  # enc3 features (encoder4)
            4: 4,  # dec4 features (encoder10 - bottleneck)
        }

    def forward(self, x: torch.Tensor, layers: Optional[List[int]] = None):
        """Forward pass with optional feature extraction.

        Args:
            x: input tensor of shape (B, C, ...)
            layers: indices of feature maps to return for contrastive loss.
                   Valid indices: 0-4 corresponding to enc0, enc1, enc2, enc3, dec4

        Returns:
            If ``layers`` is ``None`` returns only the network output.
            Otherwise returns a tuple ``(output, features)`` where ``features`` is
            a list of feature maps corresponding to the requested ``layers``.
        """
        feats: List[torch.Tensor] = []

        hidden_states_out = self.swin_unetr.swinViT(x, self.swin_unetr.normalize)
        enc0 = self.swin_unetr.encoder1(x)
        feats.append(enc0)
        enc1 = self.swin_unetr.encoder2(hidden_states_out[0])
        feats.append(enc1)
        enc2 = self.swin_unetr.encoder3(hidden_states_out[1])
        feats.append(enc2)
        enc3 = self.swin_unetr.encoder4(hidden_states_out[2])
        feats.append(enc3)
        dec4 = self.swin_unetr.encoder10(hidden_states_out[4])
        feats.append(dec4)

        dec3 = self.swin_unetr.decoder5(dec4, hidden_states_out[3])
        dec2 = self.swin_unetr.decoder4(dec3, enc3)
        dec1 = self.swin_unetr.decoder3(dec2, enc2)
        dec0 = self.swin_unetr.decoder2(dec1, enc1)
        out = self.swin_unetr.decoder1(dec0, enc0)
        logits = self.swin_unetr.out(out)

        if layers is None:
            return logits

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
        
        return logits, selected

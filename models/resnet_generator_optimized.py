"""Efficient ResNet generator feature extraction for PatchNCE training."""

from typing import Iterable, List, Optional, Tuple, Union

import torch

from models.resnet_generator import ResNetGeneratorWithFeatureExtraction


class EfficientResNetGeneratorWithFeatureExtraction(
    ResNetGeneratorWithFeatureExtraction
):
    """ResNet generator that can stop after the deepest requested NCE layer.

    Standard synthesis calls are unchanged. When ``encode_only=True``, only
    intermediate features are returned and the unused remainder of the
    generator is skipped.
    """

    def forward(
        self,
        x: torch.Tensor,
        layers: Optional[Iterable[int]] = None,
        encode_only: bool = False,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, List[torch.Tensor]],
        List[torch.Tensor],
    ]:
        if layers is None:
            return self.model(x)

        requested_layers = [int(layer) for layer in layers]
        if not requested_layers:
            return [] if encode_only else (self.model(x), [])

        requested_set = set(requested_layers)
        deepest_layer = max(requested_layers)
        captured = {}
        current = x

        for layer_index, layer in enumerate(self.model):
            current = layer(current)
            if layer_index in requested_set:
                captured[layer_index] = current

            if encode_only and layer_index >= deepest_layer:
                missing = [index for index in requested_layers if index not in captured]
                if missing:
                    raise RuntimeError(
                        f"Generator did not expose requested NCE layers: {missing}."
                    )
                return [captured[index] for index in requested_layers]

        missing = [index for index in requested_layers if index not in captured]
        if missing:
            raise RuntimeError(
                f"Generator did not expose requested NCE layers: {missing}."
            )

        return current, [captured[index] for index in requested_layers]

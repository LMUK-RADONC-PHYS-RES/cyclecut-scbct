"""Corrected CycleCUT training components.

This module keeps the existing model architecture and training loop while fixing
three PatchNCE issues:
1. translated-image features are gradient-carrying queries;
2. source-image features are detached keys;
3. direction-specific projection MLPs are created before optimizer construction.
"""

import itertools
from typing import List, Optional, Sequence, Tuple

import torch
from torch import nn, optim
from torch.nn import init

from cycle_cut import LitCycleCUT, PatchNCELoss3D


class StaticFeatureSampler3D(nn.Module):
    """Sample spatial features and project each configured feature level."""

    def __init__(
        self,
        feature_channels: Sequence[int],
        output_nc: int = 256,
        use_dropout: bool = False,
        init_gain: float = 0.02,
    ):
        super().__init__()
        self.output_nc = int(output_nc)
        self.mlps = nn.ModuleList(
            [self._make_mlp(int(channels), use_dropout, init_gain)
             for channels in feature_channels]
        )

    def _make_mlp(
        self,
        input_nc: int,
        use_dropout: bool,
        init_gain: float,
    ) -> nn.Sequential:
        layers: List[nn.Module] = [nn.Linear(input_nc, self.output_nc)]
        if use_dropout:
            layers.append(nn.Dropout(0.1))
        layers.extend([nn.ReLU(inplace=True), nn.Linear(self.output_nc, self.output_nc)])
        mlp = nn.Sequential(*layers)
        for module in mlp.modules():
            if isinstance(module, nn.Linear):
                init.xavier_normal_(module.weight, gain=init_gain)
                if module.bias is not None:
                    init.zeros_(module.bias)
        return mlp

    def forward(
        self,
        features: Sequence[torch.Tensor],
        num_patches: int,
        patch_ids: Optional[Sequence[torch.Tensor]] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        if len(features) != len(self.mlps):
            raise RuntimeError(
                f"Received {len(features)} feature maps for {len(self.mlps)} MLPs."
            )

        projected_features: List[torch.Tensor] = []
        selected_ids: List[torch.Tensor] = []

        for index, (feature, mlp) in enumerate(zip(features, self.mlps)):
            if feature.dim() == 5:
                reshaped = feature.permute(0, 2, 3, 4, 1).flatten(1, 3)
            elif feature.dim() == 4:
                reshaped = feature.permute(0, 2, 3, 1).flatten(1, 2)
            else:
                raise RuntimeError(f"Expected 4D/5D features, got {feature.dim()}D.")

            total_locations = reshaped.shape[1]
            if patch_ids is None:
                if total_locations >= num_patches:
                    ids = torch.randperm(total_locations, device=feature.device)[:num_patches]
                else:
                    ids = torch.randint(
                        0, total_locations, (num_patches,), device=feature.device
                    )
            else:
                ids = patch_ids[index]
                if torch.any(ids >= total_locations):
                    raise RuntimeError(
                        "Source and translated feature maps have incompatible sizes."
                    )

            batch_size, _, channels = reshaped.shape
            sampled = reshaped[:, ids, :]
            projected = mlp(sampled.reshape(-1, channels))
            projected_features.append(projected)
            selected_ids.append(ids)

        return projected_features, selected_ids


class CorrectedCycleCUTLoss(nn.Module):
    """CycleGAN losses plus correctly directed bidirectional PatchNCE."""

    def __init__(
        self,
        config: dict,
        generator_A2B: nn.Module,
        generator_B2A: nn.Module,
        sampler_A2B: StaticFeatureSampler3D,
        sampler_B2A: StaticFeatureSampler3D,
    ):
        super().__init__()
        self.config = config
        self.generator_A2B = generator_A2B
        self.generator_B2A = generator_B2A
        self.sampler_A2B = sampler_A2B
        self.sampler_B2A = sampler_B2A
        self.nce_layers = [int(layer) for layer in config.get("nce_layers", [4, 7, 10, 14])]
        self.num_patches = int(config.get("num_patches_contrastive", 256))
        self.criterionNCE = nn.ModuleList(
            [PatchNCELoss3D(config) for _ in self.nce_layers]
        )
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()

    def adversarial_loss(self, prediction: torch.Tensor, target_is_real: bool):
        target = torch.ones_like(prediction) if target_is_real else torch.zeros_like(prediction)
        return self.mse_loss(prediction, target)

    def cycle_consistency_loss(self, real: torch.Tensor, reconstructed: torch.Tensor):
        return self.l1_loss(real, reconstructed)

    def identity_loss(self, real: torch.Tensor, identity: torch.Tensor):
        return self.l1_loss(real, identity)

    def nce_loss(
        self,
        translated_image: torch.Tensor,
        source_features: Sequence[torch.Tensor],
        generator: nn.Module,
        config: dict,
    ) -> torch.Tensor:
        """Compare detached source keys with translated-image queries.

        The signature intentionally matches the existing training loop.
        """
        if generator is self.generator_A2B:
            sampler = self.sampler_A2B
        elif generator is self.generator_B2A:
            sampler = self.sampler_B2A
        else:
            raise RuntimeError("Unknown generator passed to PatchNCE loss.")

        key_features = [feature.detach() for feature in source_features]
        _, query_features = generator(translated_image, self.nce_layers)

        if len(query_features) != len(self.nce_layers):
            raise RuntimeError(
                f"Requested {len(self.nce_layers)} NCE levels, received "
                f"{len(query_features)}."
            )

        key_pool, patch_ids = sampler(
            key_features, num_patches=self.num_patches, patch_ids=None
        )
        query_pool, _ = sampler(
            query_features, num_patches=self.num_patches, patch_ids=patch_ids
        )

        losses = [
            criterion(query, key).mean()
            for query, key, criterion in zip(
                query_pool, key_pool, self.criterionNCE
            )
        ]
        return torch.stack(losses).mean()


class LitCycleCUTFixed(LitCycleCUT):
    """CycleCUT with corrected PatchNCE direction and trainable projection heads."""

    def __init__(self, generator_A2B: nn.Module, generator_B2A: nn.Module, config: dict):
        super().__init__(generator_A2B, generator_B2A, config)

        feature_channels_A2B = self._feature_channels(self.generator_A2B)
        feature_channels_B2A = self._feature_channels(self.generator_B2A)
        sampler_kwargs = dict(
            output_nc=int(config.get("nce_mlp_dim", config.get("feature_dim", 256))),
            use_dropout=bool(config.get("nce_dropout", False)),
        )
        self.netF_A2B = StaticFeatureSampler3D(feature_channels_A2B, **sampler_kwargs)
        self.netF_B2A = StaticFeatureSampler3D(feature_channels_B2A, **sampler_kwargs)

        # Remove the lazily initialized shared sampler from the original model.
        self.netF = None
        self.cycle_loss = CorrectedCycleCUTLoss(
            config=config,
            generator_A2B=self.generator_A2B,
            generator_B2A=self.generator_B2A,
            sampler_A2B=self.netF_A2B,
            sampler_B2A=self.netF_B2A,
        )

    def _feature_channels(self, generator: nn.Module) -> List[int]:
        spatial_dims = 3 if self.config.get("mode", "3D") == "3D" else 2
        dummy_shape = (1, 1, 32, 32, 16) if spatial_dims == 3 else (1, 1, 32, 32)
        dummy = torch.zeros(dummy_shape)
        was_training = generator.training
        generator.eval()
        try:
            with torch.no_grad():
                _, features = generator(dummy, self.config.get("nce_layers", [4, 7, 10, 14]))
        finally:
            generator.train(was_training)

        expected = len(self.config.get("nce_layers", [4, 7, 10, 14]))
        if len(features) != expected:
            raise RuntimeError(
                f"Generator returned {len(features)} NCE levels; expected {expected}."
            )
        return [int(feature.shape[1]) for feature in features]

    def configure_optimizers(self):
        lr_g = float(self.config.get("generator_lr", self.config.get("initial_lr", 2e-4)))
        lr_d = float(self.config.get("discriminator_lr", self.config.get("initial_lr", 2e-4)))
        betas = (
            float(self.config.get("beta1", 0.5)),
            float(self.config.get("beta2", 0.999)),
        )

        optimizer_g = optim.Adam(
            itertools.chain(
                self.generator_A2B.parameters(),
                self.generator_B2A.parameters(),
                self.netF_A2B.parameters(),
                self.netF_B2A.parameters(),
                self.cycle_loss.criterionNCE.parameters(),
            ),
            lr=lr_g,
            betas=betas,
        )
        optimizer_d_A = optim.Adam(self.discriminator_A.parameters(), lr=lr_d, betas=betas)
        optimizer_d_B = optim.Adam(self.discriminator_B.parameters(), lr=lr_d, betas=betas)

        max_epochs = int(self.config["max_epochs"])
        decay_epochs = int(self.config["n_epochs_decay"])

        def lambda_rule(epoch: int) -> float:
            decay_start = max_epochs - decay_epochs
            return 1.0 - max(0, epoch + 1 - decay_start) / float(decay_epochs + 1)

        optimizers = (optimizer_g, optimizer_d_A, optimizer_d_B)
        schedulers = [
            optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
            for optimizer in optimizers
        ]
        return tuple(
            {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
            for optimizer, scheduler in zip(optimizers, schedulers)
        )

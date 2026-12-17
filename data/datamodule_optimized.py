"""Data-module optimizations for CycleCUT training."""

import os
from typing import Any, Dict

from monai.data import DataLoader, PersistentDataset
from monai.transforms import Compose, EnsureTyped, RandomizableTransform

from data.datamodule import MedicalPatchDataModule


class CacheBoundary(RandomizableTransform):
    """No-op random transform marking the end of the persistent cache prefix.

    MONAI's ``PersistentDataset`` caches deterministic transforms only up to
    the first randomizable transform. Inserting this marker immediately before
    random patch sampling prevents a random crop from being cached permanently.
    """

    def __init__(self) -> None:
        super().__init__(prob=1.0)

    def __call__(self, data):
        self.randomize(None)
        return data


class MedicalPatchDataModuleOptimized(MedicalPatchDataModule):
    """Medical patch data module with optional persistent on-disk caching."""

    _tensor_keys = ("input", "target", "mask", "bone_mask")

    def get_transforms(self, stage="train"):
        transforms = super().get_transforms(stage)
        transform_list = list(transforms.transforms)

        if stage == "train":
            # Cache LoadImaged, EnsureChannelFirstd, and ToTensord, but keep the
            # random crop and all subsequent transforms dynamic on every access.
            transform_list.insert(3, CacheBoundary())

        # PersistentDataset may restore MONAI MetaTensors whose nested metadata
        # contain a mixture of MetaTensor and Tensor values. Converting the final
        # model inputs to plain tensors prevents intermittent multi-worker
        # collation failures and removes metadata that training does not use.
        transform_list.append(
            EnsureTyped(
                keys=self._tensor_keys,
                track_meta=False,
                allow_missing_keys=True,
            )
        )
        return Compose(transform_list)

    def setup(self, stage=None):
        super().setup(stage)
        cache_dir = self.config.get("cache_dir")
        if not cache_dir:
            return

        cache_dir = os.path.abspath(os.path.expanduser(cache_dir))
        # Keep this versioned because PersistentDataset cache filenames are based
        # primarily on input items; a new version avoids reusing incompatible
        # MetaTensor caches produced by older transforms.
        cache_version = str(self.config.get("cache_version", "plain_tensor_v1"))
        cache_dir = os.path.join(cache_dir, cache_version)
        os.makedirs(cache_dir, exist_ok=True)

        self.train_dataset = PersistentDataset(
            data=self.train_dataset.data,
            transform=self.train_dataset.transform,
            cache_dir=os.path.join(cache_dir, "train"),
        )
        self.val_patches = PersistentDataset(
            data=self.val_patches.data,
            transform=self.val_patches.transform,
            cache_dir=os.path.join(cache_dir, "val_patches"),
        )
        self.val_full_images_dataset = PersistentDataset(
            data=self.val_full_images_dataset.data,
            transform=self.val_full_images_dataset.transform,
            cache_dir=os.path.join(cache_dir, "val_full"),
        )

    def _loader_kwargs(self) -> Dict[str, Any]:
        num_workers = int(self.config.get("num_workers", 4))
        kwargs: Dict[str, Any] = {
            "num_workers": num_workers,
            "persistent_workers": bool(
                self.config.get("persistent_workers", False)
            )
            and num_workers > 0,
            "pin_memory": bool(self.config.get("pin_memory", True)),
        }
        if num_workers > 0:
            kwargs["prefetch_factor"] = int(
                self.config.get("prefetch_factor", 2)
            )
        return kwargs

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            **self._loader_kwargs(),
        )

    def val_dataloader(self):
        kwargs = self._loader_kwargs()
        patch_loader = DataLoader(
            self.val_patches,
            batch_size=self.batch_size,
            shuffle=False,
            **kwargs,
        )
        full_loader = DataLoader(
            self.val_full_images_dataset,
            batch_size=1,
            shuffle=False,
            **kwargs,
        )
        return [patch_loader, full_loader]

    def inference_dataloader(self):
        return DataLoader(
            self.inference_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            **self._loader_kwargs(),
        )

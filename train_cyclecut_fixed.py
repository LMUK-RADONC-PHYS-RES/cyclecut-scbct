"""Training entry point for the corrected CycleCUT implementation."""

import os
import sys
from datetime import datetime

import pytorch_lightning as pl
import torch
import wandb
import yaml
from pytorch_lightning.loggers import WandbLogger
from torch import multiprocessing as mp

from cycle_cut_fixed import LitCycleCUTFixed
from data.database import collect_database
from data.datamodule import MedicalPatchDataModule
from models.attention_unet_generator import AttentionUNetGeneratorWithFeatureExtraction
from models.resnet_generator import ResNetGeneratorWithFeatureExtraction
from models.swin_unetr_generator import SwinUNETRGeneratorWithFeatureExtraction


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_generator(config: dict):
    generator_type = config.get("generator_type", "resnet")
    spatial_dims = 3 if config.get("mode", "3D") == "3D" else 2

    if generator_type == "attention_unet":
        return AttentionUNetGeneratorWithFeatureExtraction(
            input_channels=1,
            output_channels=1,
            n_features=config.get("generator_features", 64),
            spatial_dims=spatial_dims,
            upsample_mode=config.get("upsample_mode", "transpose"),
        )

    if generator_type == "swin_unetr":
        return SwinUNETRGeneratorWithFeatureExtraction(
            img_size=tuple(config["patch_size"]),
            in_channels=1,
            out_channels=1,
            feature_size=config.get("feature_size", 48),
            spatial_dims=spatial_dims,
        )

    if generator_type == "resnet":
        return ResNetGeneratorWithFeatureExtraction(
            input_channels=1,
            output_channels=1,
            n_features=config.get("generator_features", 64),
            n_blocks=config.get("n_residual_blocks", 9),
            spatial_dims=spatial_dims,
            upsample_mode=config.get("upsample_mode", "transpose"),
        )

    raise ValueError(f"Unsupported generator type: {generator_type}")


def configure_wandb(config: dict) -> WandbLogger:
    host = config["wandb_host"]
    api_key = config["wandb_key"]
    if api_key:
        wandb.login(host=host, key=api_key)

    return WandbLogger(
        project=config["project"],
        id=datetime.now().strftime("%Y_%m_%d_%H-%M"),
        save_dir=config["save_dir"],
        config=config,
    )


def main(config_path: str) -> None:
    mp.set_sharing_strategy("file_system")
    config = load_config(config_path)
    pl.seed_everything(config.get("seed_everything", 42), workers=True)

    database = collect_database(config)
    data_module = MedicalPatchDataModule(
        config=config,
        cbct_paths=database["input_path"].tolist(),
        ct_paths=database["target_path"].tolist(),
        mask_paths=database["mask_path"].tolist(),
        set_id=database["Set"].tolist(),
        patch_size=tuple(config["patch_size"]),
        num_patches=config["num_patches"],
        batch_size=config["batch_size"],
        mode=config["mode"],
    )

    model = LitCycleCUTFixed(
        generator_A2B=build_generator(config),
        generator_B2A=build_generator(config),
        config=config,
    )

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        save_top_k=5,
        monitor="val/loss_cycle/dataloader_idx_0",
        mode="min",
        filename="cyclecut-{epoch:03d}-{val/loss_cycle/dataloader_idx_0:.4f}",
    )
    periodic_checkpoint_callback = pl.callbacks.ModelCheckpoint(
        every_n_epochs=config.get("save_every_n_epochs", 1),
        filename="cyclecut-{epoch:03d}",
    )
    learning_rate_callback = pl.callbacks.LearningRateMonitor(
        logging_interval=config.get("logging_interval", "epoch")
    )

    trainer = pl.Trainer(
        max_epochs=config["max_epochs"],
        callbacks=[
            checkpoint_callback,
            periodic_checkpoint_callback,
            learning_rate_callback,
        ],
        log_every_n_steps=config.get("log_every_n_steps", 1),
        accelerator=config["accelerator"],
        devices=config["devices"],
        logger=configure_wandb(config),
        num_sanity_val_steps=config.get("num_sanity_val_steps", 0),
        precision=config.get("precision", 16),
        detect_anomaly=config.get("detect_anomaly", False),
    )

    trainer.fit(
        model,
        datamodule=data_module,
        ckpt_path=config.get("resume_from_checkpoint"),
    )

    final_save_dir = os.path.join(config["save_dir"], "final_models")
    os.makedirs(final_save_dir, exist_ok=True)
    torch.save(model.generator_A2B.state_dict(), os.path.join(final_save_dir, "generator_A2B.pth"))
    torch.save(model.generator_B2A.state_dict(), os.path.join(final_save_dir, "generator_B2A.pth"))
    torch.save(model.netF_A2B.state_dict(), os.path.join(final_save_dir, "netF_A2B.pth"))
    torch.save(model.netF_B2A.state_dict(), os.path.join(final_save_dir, "netF_B2A.pth"))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python train_cyclecut_fixed.py <config.yaml>")
    main(sys.argv[1])

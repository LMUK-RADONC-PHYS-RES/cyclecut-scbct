# CycleCUT for CBCT-to-sCT Translation

This project trains and runs a 3D CycleCUT model for unpaired medical-image translation between cone-beam CT (CBCT) and synthetic CT (sCT). It supports two translation directions:

- **A → B:** CBCT to sCT
- **B → A:** CT to synthetic CBCT

The training objective combines adversarial, cycle-consistency, identity, and PatchNCE losses. A corrected implementation is included with direction-specific projection heads and explicitly configured feature samplers.

> **Medical-data notice:** This is a research implementation. Validate model outputs before using them in planning, diagnosis, or any other clinical workflow.

## Features

- 3D unpaired image translation with PyTorch Lightning
- ResNet, Attention U-Net, and Swin UNETR generator options
- Mask-weighted patch sampling for training
- Bidirectional CycleGAN and PatchNCE training
- Full-volume validation and checkpointing
- Sliding-window inference with MONAI
- Weights & Biases experiment logging

## Requirements

A CUDA-capable GPU is recommended for training. Inference can run on a CPU, but large 3D volumes will be substantially slower.

The main Python dependencies are:

- Python 3.10+
- PyTorch
- PyTorch Lightning
- MONAI
- SimpleITK
- NumPy
- pandas
- SciPy
- PyYAML
- Weights & Biases
- Matplotlib

Install a PyTorch build appropriate for your CUDA version, then install the remaining packages:

```bash
pip install pytorch-lightning monai SimpleITK numpy pandas scipy pyyaml wandb matplotlib tqdm
```

Some MONAI transforms also require `itk` or `nibabel`, depending on the input format.

### Docker

The repository includes two Compose-based containers under [`docker/`](./docker):

- [`docker/monai_sCT`](./docker/monai_sCT): GPU-enabled MONAI development and training environment. It builds on `projectmonai/monai`, installs the project dependencies and nnUNet, and mounts the code and medical-imaging data paths.
- [`docker/wandb`](./docker/wandb): local Weights & Biases server, exposed on host port `8082` with persistent storage in `/vol`.

Docker builds require access to the NVIDIA Container Toolkit for GPU use. The MONAI image also uses SSH forwarding while cloning a private GitLab nnUNet dependency, so an SSH agent with access to that repository must be available.

Before starting either service, review its Compose file and replace the example host paths and GPU device IDs with values appropriate for your machine:

```bash
cd docker/monai_sCT
docker compose up --build -d
docker compose exec sct_docker bash
```

Start the local W&B server separately:

```bash
cd docker/wandb
docker compose up -d
```

Then configure the training YAML's `wandb_host` to point to the host running the W&B container, for example `http://localhost:8082` when training from that host. Do not commit W&B credentials: provide `WANDB_API_KEY` securely and remove or replace any machine-specific secret in `docker/wandb/docker-compose.yml`.

## Data layout

The provided data loader expects a CSV split file and one directory per patient:

```text
DATA_ROOT/
├── patient_sets.csv
└── PATIENT_ID/
    └── output/
        ├── cbct_s2.nii.gz
        ├── ct_s2.nii.gz
        └── mask_s2.nii.gz
```

`patient_sets.csv` must contain an `ID` column and a `Set` column. For the `autoseg` database mode, the accepted split values are `train` and `val` (case-insensitive). Update the filenames and split-file path in the YAML configuration if your layout differs.

Input and target volumes are expected to be preprocessed consistently, including geometry, spacing, orientation, alignment, and intensity units. The model does not perform registration or resampling during training.

## Configuration

Example configurations are stored in [`configs/`](./configs). The main settings include:

- `database_path` and `database_set_path`: dataset and split CSV locations
- `input_fn`, `target_fn`, and `mask_fn`: input filenames
- `patch_size`, `num_patches`, and `batch_size`: patch-sampling settings
- `generator_type`: `resnet`, `attention_unet`, or `swin_unetr`
- `nce_layers`, `num_patches_contrastive`, and `lambda_nce`: PatchNCE settings
- `lambda_cycle` and `lambda_identity`: CycleCUT loss weights
- `max_epochs`: number of training epochs
- `accelerator`, `devices`, and `precision`: compute settings
- `save_dir`: checkpoint and W&B output directory

Configuration files in this repository contain machine-specific example paths. Copy an appropriate configuration and update its values for your environment before training.

Do not commit W&B API keys. Prefer the `WANDB_API_KEY` environment variable and set `wandb_key` to an empty value when the logger supports environment authentication.

## Training

The corrected training entry point is [`train_cyclecut_fixed.py`](./train_cyclecut_fixed.py):

```bash
python train_cyclecut_fixed.py configs/train_cyclecut_nce_corrected.yaml
```

The corrected model is implemented in [`cycle_cut_fixed.py`](./cycle_cut_fixed.py). It creates separate projection MLPs for each translation direction before optimizer construction, uses translated-image features as gradient-carrying PatchNCE queries, and detaches source-image features used as keys.

PyTorch Lightning saves periodic and monitored checkpoints. At the end of training, the script also saves the generator and projection-head state dictionaries under:

```text
<save_dir>/final_models/
├── generator_A2B.pth
├── generator_B2A.pth
├── netF_A2B.pth
└── netF_B2A.pth
```

## Inference

### Command-line batch inference

[`infer_cbct_to_sct.py`](./infer_cbct_to_sct.py) provides CBCT-to-sCT inference for preprocessed 3D volumes. It preserves the input geometry, performs sliding-window prediction, and optionally applies a binary mask outside the predicted region.

Example:

```bash
python infer_cbct_to_sct.py \
  --input-root /path/to/patients \
  --config configs/train_cyclecut_nce_corrected.yaml \
  --checkpoint /path/to/cyclecut.ckpt \
  --cbct-name cbct.nii.gz \
  --mask-name mask.nii.gz \
  --output-name cyclecut_sCT.mha \
  --device cuda:0
```

The input root is searched recursively for files matching `--cbct-name`. By default, each patient mask is expected beside its CBCT with the name supplied through `--mask-name`.

The script refuses to overwrite existing output files. Pass an empty mask name to disable masking:

```bash
python infer_cbct_to_sct.py \
  --input-root /path/to/patients \
  --config /path/to/config.yaml \
  --checkpoint /path/to/cyclecut.ckpt \
  --mask-name ""
```

Inference applies the same nominal intensity mapping used by training:

```text
model input = clip(HU, -1024, 3072) mapped to [-1, 1]
model output = [-1, 1] mapped back to the HU range
```

Inputs must already match the spacing, orientation, and intensity units expected by the checkpoint. The script does not resample, register, or calibrate images.

### Research inference script

[`inference.py`](./inference.py) is a repository-specific research script for generating both translation directions on a managed dataset. Its paths and model-loading settings are currently environment-specific; adapt it to your dataset and checkpoint before use.

## Project structure

```text
.
├── configs/                    # Training configurations
├── data/
│   ├── database.py             # Dataset discovery and split merging
│   ├── datamodule.py           # MONAI loading and patch transforms
│   └── datamodule_optimized.py # Persistent-dataset variant
├── docker/
│   ├── monai_sCT/              # GPU training container
│   └── wandb/                  # Local W&B server container
├── models/                     # Generators, discriminators, and NCE helpers
├── cycle_cut.py                # Base CycleCUT Lightning implementation
├── cycle_cut_fixed.py          # Corrected PatchNCE implementation
├── train_cyclecut_fixed.py     # Corrected-model training entry point
├── infer_cbct_to_sct.py        # General CBCT-to-sCT batch inference
└── inference.py                # Environment-specific bidirectional inference
```

## Checkpoint compatibility and security

Lightning checkpoints are loaded with the object structure required by the trained model. Use matching code and configuration for the generator architecture, patch size, feature layers, and projection dimensions.

Only load checkpoints from trusted sources. Standard PyTorch checkpoint loading may deserialize pickle objects and can execute arbitrary code.

## Limitations

- A fully pinned dependency lockfile is not included; the Docker requirements file should be version-pinned before reproducible production use.
- The Docker Compose files contain host-specific mounts, GPU selections, and registry/image names that must be customized.
- The data loader targets aligned CBCT/CT volumes and requires a patient mask.
- Training uses large 3D patches and is memory-intensive.
- Example configurations include machine-specific paths and must be customized.
- The models are not a replacement for validated clinical software.

## License

No license file is currently included. Add an appropriate license before distributing or reusing this project.
# cyclecut-scbct

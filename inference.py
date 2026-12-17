import os
import yaml
import torch
import SimpleITK as sitk
import numpy as np
import fnmatch
import pandas
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from models.resnet_generator import ResNetGeneratorWithFeatureExtraction
from data.datamodule import PadThenCropd, MedicalPatchDataModule

from cycle_cut import LitCycleCUT

from monai.config import KeysCollection
from torch import Tensor

from typing import Dict, Hashable, Mapping, Union, Tuple, List
from monai.transforms import MapTransform

from monai.inferers import SlidingWindowInferer

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ScaleIntensityRanged,
    RandWeightedCropd,
    ToTensord,
    CenterSpatialCropd,
    SpatialPadd,
)

def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def load_generators(checkpoint_dir, config, device):
    generator_A2B = ResNetGeneratorWithFeatureExtraction(
        input_channels=1,
        output_channels=1,
        n_features=64,
        n_blocks=config.get("n_residual_blocks", 9),
        spatial_dims=3,
        upsample_mode=config.get("upsample_mode", "transpose"),
    )
    
    generator_B2A = ResNetGeneratorWithFeatureExtraction(
        input_channels=1,
        output_channels=1,
        n_features=64,
        n_blocks=config.get("n_residual_blocks", 9),
        spatial_dims=3,
        upsample_mode=config.get("upsample_mode", "transpose"),
    )
        
    model = LitCycleCUT.load_from_checkpoint(
        checkpoint_dir, 
        generator_A2B=generator_A2B,
        generator_B2A=generator_B2A,
        config=config,
        strict=False,
        weights_only=False,
    )
    
    # Extract generators (which now have loaded weights)
    generator_A2B = model.generator_A2B
    generator_B2A = model.generator_B2A
    
    return generator_A2B, generator_B2A

def setup_transforms(config, full_image:bool = False):
    """Setup preprocessing transforms."""
    if full_image:
        transforms = Compose([
            LoadImaged(keys=["input", "target", "mask"]),
            EnsureChannelFirstd(keys=["input", "target", "mask"]),
            ToTensord(keys=["input", "target", "mask"]),
            ScaleIntensityRanged(keys=["input"], a_min=-1024, a_max=3072, b_min=-1, b_max=1, clip=True),
            ScaleIntensityRanged(keys=["target"], a_min=-1024, a_max=3072, b_min=-1, b_max=1, clip=True),
        ])
    else: 
        transforms = Compose([
            LoadImaged(keys=["input", "target", "mask"]),
            EnsureChannelFirstd(keys=["input", "target", "mask"]),
            ToTensord(keys=["input", "target", "mask"]),
            PadThenCropd(keys=["input", "target", "mask"], w_key="mask", crop_mode="random", spatial_size=config.get('patch_size'), num_samples=1),
            ScaleIntensityRanged(keys=["input"], a_min=-1024, a_max=3072, b_min=-1, b_max=1, clip=True),
            ScaleIntensityRanged(keys=["target"], a_min=-1024, a_max=3072, b_min=-1, b_max=1, clip=True),
        ])
    return transforms

def get_bounding_box(mask: Tensor):
    """ Get the bounding box of a 3D mask tensor"""
    mask_np = mask.cpu().numpy()
    z, y, x = np.where(mask_np > 0)
    return ((np.min(z), np.min(y), np.min(x)), (np.max(z), np.max(y), np.max(x)))

def reverse_scale_intensity(tensor: Tensor, a_min: float = -1024, a_max: float = 3072, b_min: float = -1, b_max: float = 1):
    """Reverse the scaling of intensity."""
    return (tensor - b_min) * (a_max - a_min) / (b_max - b_min) + a_min


device = torch.device("cuda:0")

config_path = "/code/cycle_cut/configs/train_cyclecut_nce_optimized.yaml"
checkpoint_dir = "/code/wandb/sCT_CycleCUT_ResNet_optimized_rigid/2026_10_26_14-28/checkpoints/cyclecut-epoch=199.ckpt"

config = load_config(config_path)
generator_A2B, generator_B2A = load_generators(checkpoint_dir, config, device)
transforms = setup_transforms(config, full_image=True)

# get patient sets
csv_file = '/data_full/raw/patient_sets.csv'
df = pandas.read_csv(csv_file)

# select patients from Train and Validation set
patients = df[df['Set'].isin(['Test'])]['ID'].tolist()
#patients = df[df['Set'].isin(['Train', 'Val'])]['ID'].tolist()

dataset = MedicalPatchDataModule(
    config=config,
    cbct_paths=[os.path.join(f'/data_full/raw/{patient}/output', 'cbct_s2.nii.gz') for patient in patients],
    ct_paths=[os.path.join(f'/data_full/raw/{patient}/output', 'ct_s2.nii.gz') for patient in patients],
    mask_paths=[os.path.join(f'/data_full/raw/{patient}/output', 'mask_s2.nii.gz') for patient in patients],
    set_id='inference',
    patch_size=config.get('patch_size'),
    num_patches=config.get('num_patches'),
    batch_size=1,
    mode="3D"
    )

dataset.setup_inference()
dataloader = dataset.inference_dataloader()

inferer = SlidingWindowInferer(roi_size=config['patch_size'], mode="gaussian", overlap=0.5, sigma_scale = [0.125, 0.125, 0.375],progress=False)

for idx, batch in tqdm(enumerate(dataloader),total=len(dataloader), desc="Inference Progress"):
    
    mask_tensor = batch["mask"][0].to(device)
    input_tensor = batch["input"][0].to(device)
    target_tensor = batch["target"][0].to(device)
    
    bounding_box = get_bounding_box(mask_tensor.squeeze(0))
    input_tensor = input_tensor[:, bounding_box[0][0]:bounding_box[1][0]+1, bounding_box[0][1]:bounding_box[1][1]+1, bounding_box[0][2]:bounding_box[1][2]+1]
    target_tensor = target_tensor[:, bounding_box[0][0]:bounding_box[1][0]+1, bounding_box[0][1]:bounding_box[1][1]+1, bounding_box[0][2]:bounding_box[1][2]+1]

    with torch.no_grad():
        sCT = inferer(inputs=input_tensor.unsqueeze(0), network=generator_A2B)
        sCBCT = inferer(inputs=target_tensor.unsqueeze(0), network=generator_B2A)

    sCT_tensor = torch.ones_like(mask_tensor) * -1
    sCT_tensor[:, bounding_box[0][0]:bounding_box[1][0]+1, bounding_box[0][1]:bounding_box[1][1]+1, bounding_box[0][2]:bounding_box[1][2]+1] = sCT
    sCT = reverse_scale_intensity(sCT_tensor)

    sCBCT_tensor = torch.ones_like(mask_tensor) * -1
    sCBCT_tensor[:, bounding_box[0][0]:bounding_box[1][0]+1, bounding_box[0][1]:bounding_box[1][1]+1, bounding_box[0][2]:bounding_box[1][2]+1] = sCBCT
    sCBCT = reverse_scale_intensity(sCBCT_tensor)

    cbct_sitk = sitk.ReadImage(batch["input_path"][0])
    cbct_np = sitk.GetArrayFromImage(cbct_sitk)

    sCT_np = sCT.squeeze(0).squeeze(0).detach().cpu().numpy()
    sCT_np = sCT_np.swapaxes(2,0)

    sCBCT_np = sCBCT.squeeze(0).squeeze(0).detach().cpu().numpy()
    sCBCT_np = sCBCT_np.swapaxes(2,0)

    mask_np = mask_tensor.squeeze(0).detach().cpu().numpy()
    mask_np = mask_np.swapaxes(2,0)
    
    mask_sitk = sitk.GetImageFromArray(mask_np)
    mask_sitk.CopyInformation(cbct_sitk)
    
    sCT_sitk = sitk.GetImageFromArray(sCT_np)
    sCT_sitk.CopyInformation(cbct_sitk)

    sCBCT_sitk = sitk.GetImageFromArray(sCBCT_np)
    sCBCT_sitk.CopyInformation(cbct_sitk)

    sCT_sitk[mask_sitk == 0] = -1024
    sCBCT_sitk[mask_sitk == 0] = -1024
    
    image_dir = batch["input_path"][0][:-15]

    sitk.WriteImage(sCT_sitk, os.path.join(image_dir, 'cyclecut_sCT_fixed_rigid.mha'))
    sitk.WriteImage(sCBCT_sitk, os.path.join(image_dir,'cyclecut_sCBCT_fixed_rigid.mha'))
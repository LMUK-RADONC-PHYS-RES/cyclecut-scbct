import pytorch_lightning as pl
from torch import Tensor
from torch.utils.data import DataLoader
from torch.utils.data import DataLoader, random_split
from monai.data import Dataset, DataLoader
from monai.transforms import Compose, LoadImaged, ToTensord, RandWeightedCropd, EnsureChannelFirstd, ScaleIntensityRanged, CenterSpatialCropd, MaskIntensityd, CopyItemsd, SqueezeDimd, SpatialPadd
from monai.transforms import MapTransform
from monai.config import KeysCollection
from typing import Dict, Hashable, Mapping, Union, Tuple, List

from scipy.ndimage import binary_dilation

class BinaryThresholdd(MapTransform):
    """
    Custom MONAI transform to threshold an image into a binary mask.
    
    Args:
        keys (list[str]): The keys to apply the transform to.
        threshold (float): The threshold value.
        above (bool): If True, set values > threshold to 1, else 0.
    """
    
    def __init__(self, keys, threshold=170.0, dilation_iterations=None):
        super().__init__(keys)
        self.threshold = threshold
        self.dilation_iterations = dilation_iterations

    def __call__(self, data):
        d = dict(data)  # Copy the input dictionary
        
        for key in self.keys:
            img = d[key]

            # Apply thresholding: > threshold -> 1, else -> 0
            d[key] = (img > self.threshold)

            # Dilate if set TODO: figure out options (structuring element?)
            if self.dilation_iterations is not None:
                d[key] = binary_dilation(d[key], iterations=self.dilation_iterations)
            
            d[key] = d[key].float()
                
        return d

class PadThenCropd(MapTransform):
    """
    A transform that ensures the output image has the given spatial_size
    by first padding any smaller dimensions and then cropping all dimensions.

    Args:
        keys: Keys of the corresponding items to be transformed.
        spatial_size: The desired final spatial size of the image.
        crop_mode: The cropping mode. Must be 'weighted' or 'center'.
        w_key: The key for the weight map, required if crop_mode is 'weighted'.
        num_samples: The number of samples for RandWeightedCropd.
        pad_mode: The padding mode for SpatialPadd. Defaults to "constant".
    """

    def __init__(
        self,
        keys: KeysCollection,
        spatial_size: Union[Tuple[int, ...], List[int]],
        crop_mode: str,
        w_key: str = None,
        num_samples: int = 1,
        pad_mode: str = "minimum",
    ):
        super().__init__(keys, allow_missing_keys=False)
        if crop_mode not in ['random', 'center']:
            raise ValueError(f"crop_mode must be 'random' or 'center', but got '{crop_mode}'")
        if crop_mode == 'random' and w_key is None:
            raise ValueError("w_key must be provided for 'random' crop_mode.")

        self.spatial_size = tuple(spatial_size)
        self.crop_mode = crop_mode
        self.pad_mode = pad_mode

        # Initialize the appropriate cropper
        if self.crop_mode == 'random':
            self.cropper = RandWeightedCropd(
                keys=self.keys,
                w_key=w_key,
                spatial_size=self.spatial_size,
                num_samples=num_samples,
            )
        elif self.crop_mode == 'center':
            self.cropper = CenterSpatialCropd(
                keys=self.keys,
                roi_size=self.spatial_size,
            )
        else:
            raise ValueError(f"Unsupported crop_mode: {self.crop_mode}")
        
    def __call__(self, data: Mapping[Hashable, Tensor]) -> Dict[Hashable, Tensor]:
        d = dict(data)
        img_size = d[self.keys[0]].shape[1:] # Assumes Channel, H, W, D
        padding_target_size = [max(i, j) for i, j in zip(img_size, self.spatial_size)]

        if tuple(padding_target_size) != img_size:
            padder = SpatialPadd(
                keys=self.keys,
                spatial_size=padding_target_size,
                method="symmetric",
                mode=self.pad_mode,
            )
            d = padder(d)
            
        cropped_data = self.cropper(d)

        if self.crop_mode == 'weighted':
            return cropped_data[0]
        return cropped_data

class MedicalPatchDataModule(pl.LightningDataModule):
    def __init__(self, config, cbct_paths, ct_paths, mask_paths, set_id, patch_size, num_patches, batch_size=4, mode="3D"):
        """
        Args:
        config (dict): Configuration dictionary containing dataset parameters.
            cbct_paths (list of str): Paths to input images.
            ct_paths (list of str): Paths to target images.
            mask_paths (list of str): Paths to mask images.
            set_id (list of str): List indicating the dataset split ('train' or 'val') for each image.
            patch_size (tuple): Desired patch size (D, H, W).
            num_patches (int): Number of patches to extract per image.
            batch_size (int): Batch size.
            mode (str): Mode of operation, either "2D" or "3D".
        """
        super().__init__()
        self.cbct_paths = cbct_paths
        self.ct_paths = ct_paths
        self.mask_paths = mask_paths
        self.set_id = set_id
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.batch_size = batch_size
        self.mode = mode
        self.config = config
    
    def get_transforms(self, stage="train"):
        
        self.transforms=[]
        
        base_transforms = [
            LoadImaged(keys=["input", "target", "mask"]),
            EnsureChannelFirstd(keys=["input", "target", "mask"]),
            ToTensord(keys=["input", "target", "mask"]),
        ]
    
        if stage == "train":
            train_transforms = [
                PadThenCropd(keys=["input", "target", "mask"], w_key="mask", crop_mode="random", spatial_size=self.patch_size, num_samples=1),
                CopyItemsd(keys=["target"], times=1,names=["bone_mask"]),
                BinaryThresholdd(keys=["bone_mask"], threshold=170),
                MaskIntensityd(keys=["bone_mask"], mask_key="mask"),
                ScaleIntensityRanged(keys=["input"], a_min=-1024, a_max=3072, b_min=-1, b_max=1, clip=True),
                ScaleIntensityRanged(keys=["target"], a_min=-1024, a_max=3072, b_min=-1, b_max=1, clip=True),
            ]
            self.transforms = base_transforms + train_transforms
            
        elif stage == "val":
            val_transforms = [
                PadThenCropd(keys=["input", "target", "mask"], crop_mode="center", spatial_size=self.patch_size),
                CopyItemsd(keys=["target"], times=1,names=["bone_mask"]),
                BinaryThresholdd(keys=["bone_mask"], threshold=170),
                MaskIntensityd(keys=["bone_mask"], mask_key="mask"),
                ScaleIntensityRanged(keys=["input"], a_min=-1024, a_max=3072, b_min=-1, b_max=1, clip=True),
                ScaleIntensityRanged(keys=["target"], a_min=-1024, a_max=3072, b_min=-1, b_max=1, clip=True),
            ]
            self.transforms = base_transforms + val_transforms
         
        elif stage == "val_full_image":
            val_full_images_transforms = [
                CopyItemsd(keys=["target"], times=1,names=["bone_mask"]),
                BinaryThresholdd(keys=["bone_mask"], threshold=170),
                MaskIntensityd(keys=["bone_mask"], mask_key="mask"),
                ScaleIntensityRanged(keys=["input"], a_min=-1024, a_max=3072, b_min=-1, b_max=1, clip=True),
                ScaleIntensityRanged(keys=["target"], a_min=-1024, a_max=3072, b_min=-1, b_max=1, clip=True),
            ]
            if self.mode == "2D":
                pad = [SpatialPadd(keys=["input", "target", "mask"], spatial_size=[512,512,-1], method="symmetric", mode="minimum")]
                val_full_images_transforms = pad + val_full_images_transforms
            
            self.transforms = base_transforms + val_full_images_transforms
        
        elif stage == "inference":
            # Add CopyItemsd to preserve paths before LoadImaged is called in base_transforms
            inference_base_transforms = [
                CopyItemsd(keys=["input", "target", "mask"], times=1, names=["input_path", "target_path", "mask_path"]),
            ] + base_transforms

            transforms = [
                ScaleIntensityRanged(keys=["input"], a_min=-1024, a_max=3072, b_min=-1, b_max=1, clip=True),
                ScaleIntensityRanged(keys=["target"], a_min=-1024, a_max=3072, b_min=-1, b_max=1, clip=True),
            ]
            
            self.transforms = inference_base_transforms + transforms
        
        if self.mode == "2D" and stage != "val_full_image":
            squeeze = [SqueezeDimd(keys=["input", "target", "mask", "bone_mask"], dim=3)]
            self.transforms = self.transforms + squeeze

        return Compose(self.transforms)
        
                        
    def setup(self, stage=None):
        train_cbct_paths = [x for x, y in zip(self.cbct_paths, self.set_id) if y == 'train']
        train_ct_paths = [x for x, y in zip(self.ct_paths, self.set_id) if y == 'train']
        train_mask_paths = [x for x, y in zip(self.mask_paths, self.set_id) if y == 'train']
        # copy each line in the list num_patches times
        train_input_patch_paths = [item for item in train_cbct_paths for i in range(self.num_patches)]
        train_mask_patch_paths = [item for item in train_mask_paths for i in range(self.num_patches)]
        train_target_patch_paths = [item for item in train_ct_paths for i in range(self.num_patches)]
        
        val_cbct_paths = [x for x, y in zip(self.cbct_paths, self.set_id) if y == 'val']
        val_ct_paths = [x for x, y in zip(self.ct_paths, self.set_id) if y == 'val']
        val_mask_paths = [x for x, y in zip(self.mask_paths, self.set_id) if y == 'val']
        
        val_input_patch_paths = val_cbct_paths
        val_mask_patch_paths = val_mask_paths
        val_target_patch_paths = val_ct_paths
        
        train_data_dicts = [
            {"input": input_path, "target": target_path, "mask": mask_path} for 
            input_path, target_path, mask_path in 
            zip(train_input_patch_paths, train_target_patch_paths, train_mask_patch_paths)
            ]
        
        val_data_dicts = [
            {"input": input_path, "target": target_path, "mask": mask_path} for 
            input_path, target_path, mask_path in 
            zip(val_input_patch_paths, val_target_patch_paths, val_mask_patch_paths)
            ]
        
        val_full_images_dicts = [
            {"input": input_path, "target": target_path, "mask": mask_path} for 
            input_path, target_path, mask_path in 
            zip(val_cbct_paths, val_ct_paths, val_mask_paths)
        ]

        transforms_train = self.get_transforms(stage="train")
        transforms_val = self.get_transforms(stage="val")
        transforms_full_image_val = self.get_transforms(stage="val_full_image")
        
        self.train_dataset = Dataset(data=train_data_dicts, transform=transforms_train)
        self.val_patches = Dataset(data=val_data_dicts, transform=transforms_val)
        self.val_full_images_dataset = Dataset(data=val_full_images_dicts, transform=transforms_full_image_val)

    def setup_inference(self):
        """
        Setup for inference mode.
        Args:
            cbct_paths (list of str): Paths to input images.
            ct_paths (list of str): Paths to target images.
            mask_paths (list of str): Paths to mask images.
        """
        cbct_paths_inference = self.cbct_paths
        ct_paths_inference = self.ct_paths
        mask_paths_inference = self.mask_paths
        
        inference_data_dicts = [
            {"input": input_path, "target": target_path, "mask": mask_path} for 
            input_path, target_path, mask_path in 
            zip(cbct_paths_inference, ct_paths_inference, mask_paths_inference)
            ]
        
        transforms_inference = self.get_transforms(stage="inference")
        self.inference_dataset = Dataset(data=inference_data_dicts, transform=transforms_inference)
        
    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.config["num_workers"], persistent_workers=self.config["persistent_workers"], pin_memory=self.config["pin_memory"], prefetch_factor=self.config["prefetch_factor"])

    def val_dataloader(self):
        dl_patches = DataLoader(self.val_patches, batch_size=self.batch_size, shuffle=False, num_workers=self.config["num_workers"], persistent_workers=self.config["persistent_workers"], pin_memory=self.config["pin_memory"], prefetch_factor=self.config["prefetch_factor"])
        dl_full_images = DataLoader(self.val_full_images_dataset, batch_size=1, shuffle=False, num_workers=self.config["num_workers"], persistent_workers=self.config["persistent_workers"], pin_memory=self.config["pin_memory"], prefetch_factor=self.config["prefetch_factor"])
        return [dl_patches, dl_full_images]
    
    def inference_dataloader(self):
        return DataLoader(self.inference_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.config["num_workers"], persistent_workers=self.config["persistent_workers"], pin_memory=self.config["pin_memory"], prefetch_factor=self.config["prefetch_factor"])

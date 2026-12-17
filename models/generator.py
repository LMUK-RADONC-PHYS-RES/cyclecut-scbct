import os
import pytorch_lightning as pl
import SimpleITK as sitk
from torch import optim, nn, save
import numpy as np
from monai.inferers import SlidingWindowInferer, SliceInferer
from monai.losses import PerceptualLoss
import wandb
import matplotlib.pyplot as plt
import tempfile

def hu_to_norm(hu, hu_min=-1024, hu_max=3072):
    return 2 * (hu - hu_min) / (hu_max - hu_min) - 1

def window(img_normalized, window=1000, level=0, min=-1024, max=3072):
    # Convert window/level bounds from HU to normalized values
    lower_hu = level - window / 2
    upper_hu = level + window / 2
    lower_norm = hu_to_norm(lower_hu, min, max)
    upper_norm = hu_to_norm(upper_hu, min, max)

    # Clip and scale to [-1, 1]
    img_clipped = np.clip(img_normalized, lower_norm, upper_norm)
    windowed_img = 2 * (img_clipped - lower_norm) / (upper_norm - lower_norm) - 1
    return windowed_img

def get_slice_for_visualization(tensor, slice_idx=None):
    """
    Extract a 2D slice from either 2D or 3D tensor for visualization.
    For 2D: returns the tensor as is
    For 3D: returns the specified slice (default: middle slice)
    """
    if len(tensor.shape) == 4:  # 2D case: [batch, channel, height, width]
        return tensor[0, 0, :, :].cpu().detach().numpy()
    elif len(tensor.shape) == 5:  # 3D case: [batch, channel, height, width, depth]
        if slice_idx is None:
            slice_idx = tensor.shape[4] // 2  # middle slice
        return tensor[0, 0, :, :, slice_idx].cpu().detach().numpy()
    else:
        raise ValueError(f"Unexpected tensor shape: {tensor.shape}")

def generate_image(input_tensor, target_tensor, predicted_tensor, transpose=False):
    """
    Generate a matplotlib image from input, target, and predicted tensors for visualization and logging with wandb
    """
    input_slice = get_slice_for_visualization(input_tensor)
    target_slice = get_slice_for_visualization(target_tensor)
    predicted_slice = get_slice_for_visualization(predicted_tensor)

    if transpose:
        input_slice = input_slice.T
        target_slice = target_slice.T
        predicted_slice = predicted_slice.T

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(input_slice, cmap='gray', vmin=-0.9, vmax=-0.1)
    axes[0].set_title('Input', color='white')
    axes[0].axis('off')

    axes[1].imshow(target_slice, cmap='gray', vmin=-0.9, vmax=-0.1)
    axes[1].set_title('Target', color='white')
    axes[1].axis('off')

    axes[2].imshow(predicted_slice, cmap='gray', vmin=-0.9, vmax=-0.1)
    axes[2].set_title('Predicted', color='white')
    axes[2].axis('off')

    # Set background color to black of the entire figure
    fig.patch.set_facecolor('black')
    # Set background color of each axis to black
    for ax in axes:
        ax.set_facecolor('black')

    plt.tight_layout()
    plt.close(fig)
    
    return fig


class LitImageGenerator(pl.LightningModule):
    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.config = config
        if self.config["mode"] == "2D":
            print(self.config["patch_size"][0:2])
            self.full_image_inferer = SliceInferer(roi_size=self.config["patch_size"][0:2], sw_batch_size=1, spatial_dim=2)
        else:
            self.full_image_inferer = SlidingWindowInferer(roi_size=self.config["patch_size"], mode="gaussian")
        
        if self.config["perceptual_weight"] != 0:
            if self.config["mode"] == "2D":
                self.perceptual_loss = PerceptualLoss(
                    spatial_dims=2,
                    network_type='resnet50',
                    is_fake_3d=False)
            else:
                self.perceptual_loss = PerceptualLoss(
                    spatial_dims=3,
                    network_type='resnet50',
                    is_fake_3d=True)

    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        y_hat = self.model(batch['input'])
        loss_mse = nn.functional.mse_loss(y_hat, batch['target'], weight = batch["mask"] + self.config['bone_weight'] * batch['bone_mask'])
        if self.config["perceptual_weight"] != 0:
            loss_perceptual = self.perceptual_loss(y_hat, batch['target'])
            loss = self.config['mse_weight'] * loss_mse + self.config['perceptual_weight'] * loss_perceptual
        else:
            loss = self.config['mse_weight'] * loss_mse
        # Logging to TensorBoard (if installed) by default
        self.log("loss_mse", loss_mse)
        if self.config["perceptual_weight"] != 0:
            self.log("loss_perceptual", loss_perceptual)
        self.log("train_loss", loss)

        if batch_idx == 0:

            target_slice = get_slice_for_visualization(batch['target'], slice_idx=16)
            mask_slice = get_slice_for_visualization(batch["mask"], slice_idx=16)
            bone_mask_slice = get_slice_for_visualization(batch["bone_mask"], slice_idx=16)
            
            target_with_masks = wandb.Image(
                target_slice,
                masks={
                    "mask": {"mask_data": mask_slice.astype(int), "class_labels": {0:"no patient", 1:"patient"}},
                    "bone_mask": {"mask_data": bone_mask_slice.astype(int), "class_labels": {0:"no bone", 1:"bone"}}
                },
                caption="target"
            )
            wandb.log({"train": target_with_masks })
        return loss
    
    def validation_step(self, batch, batch_idx, dataloader_idx):
        if dataloader_idx == 0: # Validating on patches
            y_hat = self.model(batch['input'])
            val_loss = nn.functional.mse_loss(y_hat, batch['target'], weight=batch['mask'])
            self.log("val_loss", val_loss, sync_dist=True, on_epoch=True, prog_bar=True)
            y_hat[batch['mask']==0]=-1024  # mask y_hat
            if batch_idx == 0:
                fig = generate_image(
                    input_tensor=batch['input'],
                    target_tensor=batch['target'],
                    predicted_tensor=y_hat
                )
                # make a temp directory using
                with tempfile.TemporaryDirectory() as temp_dir:
                    fig.savefig(os.path.join(temp_dir, "val_image.png"))
                    self.logger.log_image(
                        key="val",
                        images=[os.path.join(temp_dir, "val_image.png")],
                        caption=["Val"]
                        )
            return val_loss
        
        elif dataloader_idx == 1: # Validating on full images
            y_hat = self.full_image_inferer(inputs=batch['input'], network=self.model)
            val_loss = nn.functional.mse_loss(y_hat, batch['target'], weight=batch['mask'])
            self.log("val_loss", val_loss, sync_dist=True, on_epoch=True, prog_bar=True)

            # mask y_hat
            y_hat[batch['mask']==0]=-1024  # mask y_hat

            if batch_idx == 0:
                fig = generate_image(
                    input_tensor=batch['input'],
                    target_tensor=batch['target'],
                    predicted_tensor=y_hat,
                    transpose=True
                )
                # make a temp directory using
                with tempfile.TemporaryDirectory() as temp_dir:
                    fig.savefig(os.path.join(temp_dir, "val_full_image.png"))
                    self.logger.log_image(
                        key="val_full_image",
                        images=[os.path.join(temp_dir, "val_full_image.png")],
                        caption=["Val Full Image"]
                        )
            return val_loss
    
    def forward(self, x):
        return self.model(x)
    
    def bone_mse_loss(self, y_hat, y, threshold=150):
        """
        Calculate the MSE loss for the bone region.
        """
         
        bone_mask = y > 150
        bone_loss = nn.functional.mse_loss(y_hat[bone_mask], y[bone_mask])
        return bone_loss

    def configure_optimizers(self):
        optimizer = optim.Adam(self.model.parameters(), lr=float(self.config['initial_lr']))
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=int(self.config['step_size']), gamma=float(self.config['gamma']))
        scheduler = {
            'scheduler': scheduler,
            'interval': 'epoch',
            'frequency': 1,
            'strict': True,
            'name': 'lr'
        }
        return {
            'optimizer': optimizer,
            'lr_scheduler': scheduler
        }

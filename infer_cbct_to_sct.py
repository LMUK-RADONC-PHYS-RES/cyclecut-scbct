"""CBCT -> sCT with the existing 3D CycleCUT ResNet checkpoint.

Inputs must already match the training spacing, orientation and intensity units.
No resampling, registration or intensity calibration is performed here.
"""
import argparse
from pathlib import Path

import time
import resource
import sys

import numpy as np
import SimpleITK as sitk
import torch
import yaml
from monai.inferers import SlidingWindowInferer

from models.resnet_generator import ResNetGeneratorWithFeatureExtraction


def load_generator(checkpoint_path, config, device):
    generator = ResNetGeneratorWithFeatureExtraction(
        input_channels=1,
        output_channels=1,
        n_features=config.get("generator_features", 64),
        n_blocks=config.get("n_residual_blocks", 9),
        spatial_dims=3,
        upsample_mode=config.get("upsample_mode", "transpose"),
    )
    # Load only A2B; no Lightning module, discriminator or B2A model needed.
    # This Lightning checkpoint contains MONAI metadata. Use only your trusted
    # training checkpoints, since weights_only=False permits pickle execution.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    prefix = "generator_A2B."
    weights = {
        key[len(prefix):]: value
        for key, value in checkpoint["state_dict"].items()
        if key.startswith(prefix)
    }
    if not weights:
        raise ValueError("Checkpoint has no generator_A2B weights")
    generator.load_state_dict(weights, strict=True)
    return generator.to(device).eval()


def read_xyz(path):
    image = sitk.ReadImage(str(path))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"Expected a scalar 3D image: {path}")
    # SimpleITK arrays are Z,Y,X; the existing MONAI pipeline uses X,Y,Z.
    array = sitk.GetArrayFromImage(image).transpose(2, 1, 0).copy()
    return image, array


@torch.inference_mode()
def predict(cbct_path, output_path, generator, inferer, mask_path=None):
    reference, cbct = read_xyz(cbct_path)
    if not np.isfinite(cbct).all():
        raise ValueError(f"Non-finite CBCT intensities: {cbct_path}")
    mask = None
    region = tuple(slice(0, size) for size in cbct.shape)
    if mask_path is not None:
        mask_image, mask_array = read_xyz(mask_path)
        if mask_image.GetSize() != reference.GetSize() or any(
            not np.allclose(getattr(mask_image, attr)(), getattr(reference, attr)(),
                            rtol=0, atol=1e-5)
            for attr in ("GetSpacing", "GetOrigin", "GetDirection")
        ):
            raise ValueError(f"Mask and CBCT geometry differ: {mask_path}")
        mask = mask_array > 0
        coordinates = np.where(mask)
        if coordinates[0].size == 0:
            raise ValueError(f"Empty mask: {mask_path}")
        region = tuple(slice(int(c.min()), int(c.max()) + 1) for c in coordinates)

    # Keep the full volume and stitched prediction on CPU; only patches use GPU.
    cropped = cbct[region].astype(np.float32)
    cropped = (np.clip(cropped, -1024, 3072) + 1024) / 2048 - 1
    inputs = torch.from_numpy(np.ascontiguousarray(cropped))[None, None]
    prediction = inferer(inputs=inputs, network=generator)
    predicted_hu = (prediction[0, 0].cpu().numpy() + 1) * 2048 - 1024
    if predicted_hu.shape != cropped.shape or not np.isfinite(predicted_hu).all():
        raise ValueError("Prediction has an invalid shape or non-finite values")
    result = np.full(cbct.shape, -1024, dtype=np.float32)
    result[region] = predicted_hu
    if mask is not None:
        result[~mask] = -1024
    output = sitk.GetImageFromArray(result.transpose(2, 1, 0).copy())
    output.CopyInformation(reference)
    sitk.WriteImage(output, str(output_path), True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True,
                        help="Folder containing patient subfolders")
    parser.add_argument("--cbct-name", default="cbct.nii.gz")
    parser.add_argument("--mask-name", default="mask.nii.gz",
                        help="Mask beside each CBCT; use an empty string for no mask")
    parser.add_argument("--output-name", default="cyclecut_sCT_external.mha")
    parser.add_argument("--config", type=Path, default=Path(
        "/code/cycle_cut/configs/train_cyclecut_nce_fixed_1208.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=Path(
        "/code/wandb/sCT_CycleCUT_ResNet_fixed/2025_12_08_20-39/checkpoints/cyclecut-epoch=199.ckpt"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    for name in (args.cbct_name, args.output_name, args.mask_name):
        if name and Path(name).name != name:
            parser.error("Image names must be filenames without a directory")
    if args.output_name in (args.cbct_name, args.mask_name):
        parser.error("Output filename must differ from input filenames")
    paths = sorted(args.input_root.rglob(args.cbct_name))
    if not paths:
        parser.error(f"No {args.cbct_name} found under {args.input_root}")
    jobs = []
    for path in paths:
        output = path.with_name(args.output_name)
        mask = path.with_name(args.mask_name) if args.mask_name else None
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite {output}")
        if mask is not None and not mask.is_file():
            raise FileNotFoundError(mask)
        jobs.append((path, output, mask))
    with args.config.open() as handle:
        config = yaml.safe_load(handle)
    if config.get("mode", "3D") != "3D":
        raise ValueError("This script requires a 3D model config")
    generator = load_generator(args.checkpoint, config, args.device)
    inferer = SlidingWindowInferer(
        roi_size=config["patch_size"], sw_batch_size=1,
        overlap=0.5, mode="gaussian", sigma_scale=[0.125, 0.125, 0.375],
        padding_mode="constant", cval=-1,
        sw_device=args.device, device="cpu", progress=False,
    )
    device = torch.device(args.device)
    use_cuda = device.type == "cuda"

    for index, (path, output, mask) in enumerate(jobs, start=1):
        print(f"[{index}/{len(jobs)}] {path} -> {output}", flush=True)

        if use_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        start = time.perf_counter()
        predict(path, output, generator, inferer, mask)

        if use_cuda:
            torch.cuda.synchronize(device)

        elapsed = time.perf_counter() - start

        # Process-wide high-water mark: includes model loading and earlier patients.
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_ram_gib = peak_rss / (
            1024**3 if sys.platform == "darwin" else 1024**2
        )

        print(f"  End-to-end time: {elapsed:.2f} s")
        print(f"  Process peak CPU RAM so far: {peak_ram_gib:.2f} GiB")

        if use_cuda:
            allocated = torch.cuda.max_memory_allocated(device) / 1024**3
            reserved = torch.cuda.max_memory_reserved(device) / 1024**3
            print(f"  Peak GPU allocated: {allocated:.2f} GiB")
            print(f"  Peak GPU reserved:  {reserved:.2f} GiB")


if __name__ == "__main__":
    main()

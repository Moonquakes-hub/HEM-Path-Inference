"""Pair discovery and bounded-memory full-resolution inference."""

from dataclasses import dataclass
from pathlib import Path
import os
import tempfile

import numpy as np
from PIL import Image
import torch

from .model import HEMPath, fuse_features

DEFAULT_WEIGHTS = Path("weights/final_weights.npz")
INPUT_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
OUTPUT_FORMATS = {".png": "PNG", ".tif": "TIFF", ".tiff": "TIFF"}


@dataclass(frozen=True)
class Pair:
    he: Path
    mpm: Path
    output: Path


def indexed_images(folder):
    images = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in INPUT_EXTENSIONS:
            continue
        key = path.relative_to(folder).with_suffix("").as_posix().casefold()
        if key in images:
            raise ValueError(f"Duplicate image basename: {images[key]} and {path}")
        images[key] = path
    return images


def batch_pairs(root, output):
    if not root.is_dir():
        raise ValueError(f"Input directory not found: {root}")
    groups = [root] if (root / "HE").exists() or (root / "MPM").exists() else [
        child for child in sorted(root.iterdir()) if child.is_dir()
        and ((child / "HE").exists() or (child / "MPM").exists())
    ]
    if not groups:
        raise ValueError(f"Expected HE/ and MPM/ folders in {root} or its immediate subfolders")
    pairs = []
    for group in groups:
        he_folder, mpm_folder = group / "HE", group / "MPM"
        if not he_folder.is_dir() or not mpm_folder.is_dir():
            raise ValueError(f"Both HE/ and MPM/ are required in {group}")
        he, mpm = indexed_images(he_folder), indexed_images(mpm_folder)
        if he.keys() != mpm.keys():
            missing = [f"{he[key].name} needs MPM" for key in sorted(he.keys() - mpm.keys())]
            missing += [f"{mpm[key].name} needs HE" for key in sorted(mpm.keys() - he.keys())]
            raise ValueError(f"Unmatched files in {group}: {', '.join(missing[:8])}"
                             f"{' …' if len(missing) > 8 else ''}")
        if not he:
            raise ValueError(f"No supported image pairs in {group}")
        for key, image in he.items():
            name = image.relative_to(he_folder).with_suffix(".png")
            pairs.append(Pair(image, mpm[key], output / group.relative_to(root) / name))
    return pairs


def read_rgb(path):
    with Image.open(path) as image:
        bits = getattr(image, "tag_v2", {}).get(258, ())
        rgb16 = image.mode == "RGB" and bits == (16, 16, 16)
        if image.mode not in ("RGB", "RGBA", "L", "P") or (
            bits and any(bit > 8 for bit in bits) and not rgb16
        ):
            raise ValueError(f"Expected 8-bit image data or a 16-bit RGB TIFF: {path} ({image.mode})")
        if getattr(image, "n_frames", 1) != 1 or image.getexif().get(274, 1) != 1:
            raise ValueError(f"Export a single image with orientation applied: {path}")
        return np.array(image.convert("RGB"))


class Predictor:
    def __init__(self, weights=DEFAULT_WEIGHTS, device="auto", tile_size=512):
        if not weights.is_file():
            raise ValueError(f"Checkpoint not found: {weights}. See weights/README.md.")
        if tile_size < 32 or tile_size % 16:
            raise ValueError("Tile size must be a multiple of 16 and at least 32")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this PyTorch installation; use --device cpu")
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.device = torch.device(device)
        self.tile_size = tile_size
        if self.device.type == "cuda":
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        self.model = HEMPath()
        self.model.load_weights(weights)
        self.model.to(self.device).eval()

    def encode(self, rgb):
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0)
        return self.model.encode(tensor.to(self.device, dtype=torch.float32) / 255 * 2 - 1)

    @torch.inference_mode()
    def predict(self, he, mpm):
        if he.shape != mpm.shape:
            raise ValueError(f"HE and MPM must have the same size ({he.shape} vs {mpm.shape})")
        height, width = he.shape[:2]
        # Four pooling stages need multiples of 16 and at least two bottom pixels.
        ph, pw = max(32, (height + 15) // 16 * 16), max(32, (width + 15) // 16 * 16)
        padding = ((0, ph-height), (0, pw-width), (0, 0))
        he = np.pad(he, padding, mode="reflect")
        mpm = np.pad(mpm, padding, mode="reflect")
        result = np.empty((height, width, 3), dtype=np.uint8)
        halo = 96
        for y in range(0, height, self.tile_size):
            for x in range(0, width, self.tile_size):
                y1, x1 = min(y+self.tile_size, height), min(x+self.tile_size, width)
                top, left = max(0, y-halo), max(0, x-halo)
                bottom, right = min(ph, y+self.tile_size+halo), min(pw, x+self.tile_size+halo)
                region = np.s_[top:bottom, left:right]
                fused = fuse_features(self.encode(he[region]), self.encode(mpm[region]))
                decoded = self.model.decode(fused)
                core = decoded[0, :, y-top:y1-top, x-left:x1-left]
                pixels = ((core + 1) / 2).clamp(0, 1) * 255
                result[y:y1, x:x1] = torch.floor(pixels + 0.5).to(torch.uint8).permute(1, 2, 0).cpu()
                del fused, decoded, core, pixels
        return result


def run_pairs(pairs, weights=DEFAULT_WEIGHTS, device="auto", tile_size=512, overwrite=False, log=print):
    inputs = {source.resolve() for pair in pairs for source in (pair.he, pair.mpm)}
    for pair in pairs:
        if pair.output.suffix.lower() not in OUTPUT_FORMATS:
            raise ValueError(f"Output must be PNG or TIFF: {pair.output}")
        if pair.output.resolve() in inputs:
            raise ValueError(f"Output points at a source image: {pair.output}")
        if pair.output.exists() and (not overwrite or not pair.output.is_file()):
            raise ValueError(f"Output already exists: {pair.output}")

    predictor = Predictor(weights, device, tile_size)
    log(f"HEM-Path | {predictor.device} | {len(pairs)} pair(s) | tile {tile_size}")
    for index, pair in enumerate(pairs, 1):
        try:
            result = predictor.predict(read_rgb(pair.he), read_rgb(pair.mpm))
        except torch.cuda.OutOfMemoryError as exc:
            raise ValueError("CUDA memory insufficient. Try --tile-size 256 or --device cpu.") from exc
        except (OSError, ValueError) as exc:
            raise ValueError(f"{pair.he.name}: {exc}") from exc
        pair.output.parent.mkdir(parents=True, exist_ok=True)
        image_format = OUTPUT_FORMATS[pair.output.suffix.lower()]
        options = {"compression": "tiff_deflate"} if image_format == "TIFF" else {}
        with tempfile.NamedTemporaryFile(dir=pair.output.parent, suffix=".tmp", delete=False) as temp:
            temporary = Path(temp.name)
        try:
            Image.fromarray(result).save(temporary, format=image_format, **options)
            if overwrite:
                temporary.replace(pair.output)
            elif os.name == "nt":
                temporary.rename(pair.output)
            else:
                os.link(temporary, pair.output)
        finally:
            temporary.unlink(missing_ok=True)
        log(f"[{index}/{len(pairs)}] {pair.output}")

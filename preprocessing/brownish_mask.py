"""Brownish mask generation.

Generates binary TIFF masks where brownish (DAB-positive-like) pixels
are marked for each slide using pyvips for fast whole-slide processing.

Usage:
    uv run -m preprocessing.brownish_mask +data=raw/mmci_hdab.yaml mpp=0.4854
"""

from __future__ import annotations

from pathlib import Path

import hydra
import pyvips
import ray
from omegaconf import DictConfig
from openslide import OpenSlide
from rationai.masks import (
    closest_level,
    process_items,
    slide_resolution,
    write_big_tiff,
)
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger


def vips_read(path: Path, level: int) -> pyvips.Image:
    """Read a whole-slide image at the specified level using pyvips."""
    return pyvips.Image.new_from_file(str(path), level=level)


def _apply_morphology(
    mask: pyvips.Image, mpp: tuple[float, float], disc_factor: int
) -> tuple[pyvips.Image, tuple[float, float]]:
    """Apply opening then closing morphological filters to mask."""
    mpp_x, _mpp_y = mpp
    disk_size = int(disc_factor / mpp_x)

    vi_disk = pyvips.Image.black(2 * disk_size + 1, 2 * disk_size + 1) + 128
    vi_disk = vi_disk.draw_circle(255, disk_size, disk_size, disk_size, fill=True)

    result = mask.morph(vi_disk, pyvips.enums.OperationMorphology.ERODE)
    result = result.morph(vi_disk, pyvips.enums.OperationMorphology.DILATE)

    result = result.morph(vi_disk, pyvips.enums.OperationMorphology.DILATE)
    result = result.morph(vi_disk, pyvips.enums.OperationMorphology.ERODE)

    return result, mpp


def slide_color_separation(
    slide_path: Path | str,
    desired_mpp: float,
    dest_dir: Path | str,
    apply_morphology: bool = False,
    morph_disc_factor: int = 5,
) -> None:
    """Generate a binary brownish mask TIFF for a single slide."""
    slide_path = Path(slide_path)
    dest_dir = Path(dest_dir)
    with OpenSlide(slide_path) as slide:
        level = closest_level(slide, desired_mpp)
        mpp = slide_resolution(slide, level)

    slide_vips = vips_read(slide_path, level=level)
    red, green, blue, *_ = slide_vips.bandsplit()

    mask = (
        (red + green > blue + 50)
        & (red > green)
        & (green >= blue - 10)
        & (red >= 50)
        & (red < 175)
    )

    mpp_x, mpp_y = mpp

    if apply_morphology:
        mask, _ = _apply_morphology(mask, mpp, morph_disc_factor)

    mask_path = dest_dir / f"{slide_path.stem}.tiff"
    mask_path.parent.mkdir(exist_ok=True, parents=True)
    write_big_tiff(mask, path=mask_path, mpp_x=mpp_x, mpp_y=mpp_y)


@with_cli_args(["+preprocessing=brownish_masks"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(cfg: DictConfig, logger: MLFlowLogger) -> None:
    slides = hydra.utils.instantiate(cfg.dataset.slides)
    dataset_name = cfg.dataset.name

    @ray.remote
    def process_slide(slide_path: Path) -> None:
        """Process a single slide: generate brownish mask."""
        slide_color_separation(
            slide_path=slide_path,
            desired_mpp=cfg.mpp,
            dest_dir=Path(cfg.project_dir) / "brownish_masks" / dataset_name,
            apply_morphology=cfg.apply_morphology,
            morph_disc_factor=cfg.morph_disc_factor,
        )

    process_items(
        slides,
        process_item=process_slide,
        max_concurrent=cfg.get("max_concurrent", 4),
    )

    output_dir = Path(cfg.project_dir) / "brownish_masks" / dataset_name
    if output_dir.exists():
        logger.log_artifacts(local_dir=str(output_dir), artifact_path="brownish_masks")


if __name__ == "__main__":
    main()

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal


if TYPE_CHECKING:
    from collections.abc import Sequence

import mlflow
import numpy as np
import pandas as pd
import pyvips
import ray
import torch
from lightning import Callback, LightningModule, Trainer
from lightning.pytorch.callbacks import BasePredictionWriter
from rationai.masks import process_items, write_big_tiff
from torch import Tensor
from torch.utils.data import DataLoader

from lymph_nodes.data.data_module import collate_fn


def threshold_normalization(tensor: torch.Tensor, threshold: float) -> torch.Tensor:
    normalized = (tensor - threshold) / (1.0 - threshold + 1e-8)
    return torch.clamp(normalized, min=0.0, max=1.0)


class HeatmapAssembler:
    """Class for assembling heatmaps from network with scalar output.

    Enhanced to support 3 modes: 'max', 'avg', and 'linear_avg'.
    """

    def __init__(
        self,
        extent_x: int,
        extent_y: int,
        extent_tile_x: int,
        extent_tile_y: int,
        stride_x: int,
        stride_y: int,
        mode: Literal["max", "avg", "linear_avg"] = "max",
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ) -> None:
        self.mode = mode
        self.common_divisor_x = math.gcd(stride_x, extent_tile_x)
        self.common_divisor_y = math.gcd(stride_y, extent_tile_y)
        self._extent_tile_x = extent_tile_x // self.common_divisor_x
        self._extent_tile_y = extent_tile_y // self.common_divisor_y

        self._heatmap = torch.zeros(
            math.ceil(extent_y / self.common_divisor_y),
            math.ceil(extent_x / self.common_divisor_x),
            dtype=dtype,
            device=device,
        )
        self._count = torch.zeros_like(self._heatmap)

        if self.mode == "linear_avg":
            window_y = torch.bartlett_window(self._extent_tile_y, periodic=False)
            window_x = torch.bartlett_window(self._extent_tile_x, periodic=False)
            self._window = torch.outer(window_y, window_x).to(
                device=device, dtype=dtype
            )

    def update(self, values: Tensor, xs: Tensor, ys: Tensor) -> None:
        for value, x, y in zip(values, xs, ys, strict=False):
            start_x = int(x.item()) // self.common_divisor_x
            start_y = int(y.item()) // self.common_divisor_y

            roi = (
                slice(start_y, start_y + self._extent_tile_y),
                slice(start_x, start_x + self._extent_tile_x),
            )

            h_slice = self._heatmap[roi]
            if h_slice.numel() == 0:
                continue

            if self.mode == "max":
                self._heatmap[roi] = torch.maximum(
                    self._heatmap[roi], value.to(self._heatmap.dtype)
                )

            elif self.mode == "avg":
                self._heatmap[roi] += value.to(self._heatmap.dtype)
                self._count[roi] += 1

            elif self.mode == "linear_avg":
                h, w = h_slice.shape
                w_slice = self._window[:h, :w]
                self._heatmap[roi] += value.to(self._heatmap.dtype) * w_slice
                self._count[roi] += w_slice

    def compute(self) -> Tensor:
        if self.mode == "max":
            return self._heatmap
        else:
            return torch.where(self._count > 0, self._heatmap / self._count, 0.0)


def prediction_heatmap(
    slides: pd.DataFrame,
    tiles: pd.DataFrame,
    dest: str,
    level_downsample: float = 2.0,
    mode: Literal["max", "avg", "linear_avg"] = "max",
) -> None:
    """Orchestrates Ray multiprocessing to assemble heatmaps concurrently."""
    dest_path = Path(dest)
    dest_path.mkdir(exist_ok=True, parents=True)

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)

    @ray.remote
    def process_slide(slide: Any) -> None:
        slide_tiles = tiles[tiles["slide_id"] == slide.id]
        if len(slide_tiles) == 0:
            return

        t_ext_x = int(getattr(slide, "tile_extent_x", 224 * level_downsample))
        t_ext_y = int(getattr(slide, "tile_extent_y", 224 * level_downsample))

        unique_x = np.sort(slide_tiles["x"].unique())
        stride_x = int(np.min(np.diff(unique_x))) if len(unique_x) > 1 else t_ext_x
        if stride_x == 0:
            stride_x = t_ext_x

        unique_y = np.sort(slide_tiles["y"].unique())
        stride_y = int(np.min(np.diff(unique_y))) if len(unique_y) > 1 else t_ext_y
        if stride_y == 0:
            stride_y = t_ext_y

        ext_x = int(getattr(slide, "extent_x", getattr(slide, "width", 100000)))
        ext_y = int(getattr(slide, "extent_y", getattr(slide, "height", 100000)))

        assembler = HeatmapAssembler(
            extent_x=ext_x,
            extent_y=ext_y,
            extent_tile_x=t_ext_x,
            extent_tile_y=t_ext_y,
            stride_x=stride_x,
            stride_y=stride_y,
            mode=mode,
        )

        probs = torch.tensor(slide_tiles["probability"].values, dtype=torch.float32)
        xs = torch.tensor(slide_tiles["x"].values, dtype=torch.float32)
        ys = torch.tensor(slide_tiles["y"].values, dtype=torch.float32)

        assembler.update(probs, xs, ys)

        final_tensor = assembler.compute()
        final_array = (final_tensor.numpy() * 255).astype(np.uint8)
        mask = pyvips.Image.new_from_array(final_array)
        mask_path = dest_path / f"{Path(slide.path).stem}.tiff"

        mpp_x = (
            slide.mpp_x * assembler.common_divisor_x
            if getattr(slide, "mpp_x", None)
            else 0.25 * assembler.common_divisor_x
        )
        mpp_y = (
            slide.mpp_y * assembler.common_divisor_y
            if getattr(slide, "mpp_y", None)
            else 0.25 * assembler.common_divisor_y
        )

        write_big_tiff(mask, mask_path, mpp_x=mpp_x, mpp_y=mpp_y)

    active_slide_ids = tiles["slide_id"].unique()
    active_slides = slides[slides["id"].isin(active_slide_ids)]

    process_items(
        list(active_slides.itertuples()), process_item=process_slide, max_concurrent=10
    )
    mlflow.log_artifacts(str(dest_path), artifact_path="heatmaps")


def _load_slides_df(manifest_paths: list[str]) -> pd.DataFrame:
    dfs = []
    for path in manifest_paths:
        slides_file = Path(path) / "slides.parquet"
        if slides_file.exists():
            dfs.append(pd.read_parquet(slides_file))
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def _extract_rows_from_batch(batch_preds: dict, threshold: float = 0.0) -> list[dict]:
    probs_tensor = batch_preds["probs"].cpu()

    if threshold > 0.0:
        probs_tensor = threshold_normalization(probs_tensor, threshold)

    probs = probs_tensor.numpy()
    metadatas = batch_preds["metadatas"]
    n = len(probs)
    rows: list[dict] = []

    for i in range(n):
        prob = float(probs[i])

        if isinstance(metadatas, dict):
            slide_id = metadatas["slide_id"][i]
            tile_x = metadatas["tile_x"][i]
            tile_y = metadatas["tile_y"][i]
        else:
            meta = metadatas[i]
            slide_id = meta["slide_id"]
            tile_x = meta["tile_x"]
            tile_y = meta["tile_y"]

        rows.append(
            {
                "slide_id": slide_id.item() if hasattr(slide_id, "item") else slide_id,
                "x": int(tile_x.item() if hasattr(tile_x, "item") else tile_x),
                "y": int(tile_y.item() if hasattr(tile_y, "item") else tile_y),
                "probability": prob,
            }
        )
    return rows


class HeatmapWriter(BasePredictionWriter):
    def __init__(
        self,
        dest: str,
        manifest_paths: list[str] | None = None,
        level_downsample: float = 2.0,
        threshold: float = 0.0,
        mode: Literal["max", "avg", "linear_avg"] = "max",
    ) -> None:
        super().__init__(write_interval="epoch")
        self.dest = dest
        self.manifest_paths = manifest_paths or []
        self.level_downsample = level_downsample
        self.threshold = threshold
        self.mode = mode

    def write_on_batch_end(self, *args, **kwargs) -> None:
        pass

    def write_on_epoch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        predictions: Sequence[Any],
        batch_indices: Sequence[Any] | None,
    ) -> None:
        all_batches = (
            [b for dl in predictions for b in dl]
            if predictions and isinstance(predictions[0], list)
            else list(predictions)
        )

        current_threshold = getattr(pl_module, "metrics_threshold", self.threshold)

        rows = []
        for b in all_batches:
            rows.extend(_extract_rows_from_batch(b, current_threshold))

        if not rows:
            return

        tiles_df = pd.DataFrame(rows)
        slides_df = _load_slides_df(self.manifest_paths)
        prediction_heatmap(
            slides_df, tiles_df, self.dest, self.level_downsample, self.mode
        )


class ValHeatmapCallback(Callback):
    def __init__(
        self,
        dest: str,
        manifest_paths: list[str],
        batch_size: int = 512,
        num_workers: int = 4,
        level_downsample: float = 2.0,
        threshold: float = 0.0,
        mode: Literal["max", "avg", "linear_avg"] = "max",
    ) -> None:
        super().__init__()
        self.dest = dest
        self.manifest_paths = manifest_paths
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.level_downsample = level_downsample
        self.threshold = threshold
        self.mode = mode

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        val_dl = DataLoader(
            trainer.datamodule.val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )
        pl_module.eval()
        all_batches = trainer.predict(
            pl_module, dataloaders=val_dl, return_predictions=True
        )
        pl_module.train()

        if not all_batches:
            return

        current_threshold = getattr(pl_module, "metrics_threshold", self.threshold)

        rows = []
        for b in all_batches:
            rows.extend(_extract_rows_from_batch(b, current_threshold))

        tiles_df = pd.DataFrame(rows)
        slides_df = _load_slides_df(self.manifest_paths)
        prediction_heatmap(
            slides_df, tiles_df, self.dest, self.level_downsample, self.mode
        )

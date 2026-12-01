import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import cast

import albumentations as A
import hydra
import numpy as np
import pandas as pd
import timm
import torch
from huggingface_hub import login
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from timm.layers.mlp import SwiGLUPacked
from torch.utils.data import DataLoader

from lymph_nodes.data.datasets import TilesPredict


class FoundationModel(torch.nn.Module):
    def __init__(self, name: str, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim


class Virchow2(FoundationModel):
    def __init__(self, name: str) -> None:
        super().__init__(name, 2560)
        self.module = timm.create_model(
            "hf-hub:paige-ai/Virchow2",
            pretrained=True,
            mlp_layer=SwiGLUPacked,
            act_layer=torch.nn.SiLU,
        ).eval()

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.module(x)
        return torch.cat([output[:, 0], output[:, 5:].mean(1)], dim=-1)


class ProvGigaPath(FoundationModel):
    def __init__(self, name: str) -> None:
        super().__init__(name, 1536)
        self.module = timm.create_model(
            "hf_hub:prov-gigapath/prov-gigapath", pretrained=True
        ).eval()

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)


class UNI2(FoundationModel):
    def __init__(self, name: str) -> None:
        super().__init__(name, 1536)
        self.module = timm.create_model(
            "hf-hub:MahmoodLab/UNI2-h",
            pretrained=True,
            img_size=224,
            patch_size=14,
            depth=24,
            num_heads=24,
            init_values=1e-5,
            embed_dim=1536,
            mlp_ratio=2.66667 * 2,
            num_classes=0,
            no_embed_class=True,
            mlp_layer=SwiGLUPacked,
            act_layer=torch.nn.SiLU,
            reg_tokens=8,
            dynamic_img_size=True,
        ).eval()

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)


def load_dataset(uris: Iterable[str]) -> TilesPredict:
    return TilesPredict(
        uris,
        transforms=A.Compose(
            [A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))]
        ),
    )


def process_slide_dataset(
    slide_dataset,
    tile_encoder: FoundationModel,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    persistent_workers: bool,
) -> dict[str, np.ndarray | list[str]]:
    n_tiles = len(slide_dataset)

    dataloader = DataLoader(
        slide_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
    )

    slide_embeddings = torch.zeros(
        (n_tiles, tile_encoder.embed_dim), dtype=torch.float32
    )
    slide_x = torch.zeros((n_tiles,), dtype=torch.int32)
    slide_y = torch.zeros((n_tiles,), dtype=torch.int32)
    slide_ids: list[str] = [""] * n_tiles

    for i, (x, metadata) in enumerate(dataloader):
        x = x.to(device)
        embeddings = cast("torch.Tensor", tile_encoder(x))

        start = i * batch_size
        end = start + embeddings.size(0)

        slide_embeddings[start:end] = embeddings.to("cpu")
        slide_x[start:end] = metadata["x"].to("cpu")
        slide_y[start:end] = metadata["y"].to("cpu")
        slide_ids[start:end] = list(metadata["slide_id"])

    return {
        "slide_ids": slide_ids,
        "x": slide_x.numpy(),
        "y": slide_y.numpy(),
        "embeddings": slide_embeddings.numpy(),
    }


def compile_embeddings(
    dataset: TilesPredict,
    tile_encoder: FoundationModel,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    persistent_workers: bool,
) -> pd.DataFrame:
    all_data = {"slide_id": [], "x": [], "y": [], "embedding": []}

    for slide_dataset in dataset.datasets:
        try:
            result = process_slide_dataset(
                slide_dataset,
                tile_encoder,
                device,
                batch_size,
                num_workers,
                persistent_workers,
            )
            all_data["slide_id"].extend(result["slide_ids"])
            all_data["x"].append(result["x"])
            all_data["y"].append(result["y"])
            all_data["embedding"].append(result["embeddings"])
        except Exception as e:
            print(f"[embeddings.py] Error isolated in slide dataset loop: {e}")
            import traceback

            traceback.print_exc()
            sys.stdout.flush()

    return pd.DataFrame(
        {
            "slide_id": all_data["slide_id"],
            "x": np.concatenate(all_data["x"]).astype(np.int32),
            "y": np.concatenate(all_data["y"]).astype(np.int32),
            "embedding": list(np.concatenate(all_data["embedding"])),
        }
    )


@with_cli_args(["+preprocessing=embeddings"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("Hugging Face token not found.")
    login(token=hf_token)

    dest = Path(config.output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    output_tiles_path = dest / "tiles.parquet"
    output_slides_path = dest / "slides.parquet"

    if output_tiles_path.exists() and output_slides_path.exists():
        logger.log_artifacts(str(dest), artifact_path="embeddings")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tile_encoder: FoundationModel = hydra.utils.instantiate(config.tile_encoder)
    tile_encoder = tile_encoder.to(device)

    dataset = load_dataset(config.dataset.uris.values())

    is_persistent = (
        config.dataloader.persistent_workers and config.dataloader.num_workers > 0
    )
    embeddings_df = compile_embeddings(
        dataset,
        tile_encoder,
        device,
        config.dataloader.batch_size,
        config.dataloader.num_workers,
        is_persistent,
    )

    original_tiles = dataset.tiles.to_pandas()
    original_slides = dataset.slides.to_pandas()

    result_tiles = original_tiles.merge(
        embeddings_df, on=["slide_id", "x", "y"], how="left"
    )

    result_tiles.to_parquet(output_tiles_path, index=False, engine="pyarrow")
    original_slides.to_parquet(output_slides_path, index=False, engine="pyarrow")

    logger.log_artifacts(str(dest), artifact_path="embeddings")


if __name__ == "__main__":
    main()

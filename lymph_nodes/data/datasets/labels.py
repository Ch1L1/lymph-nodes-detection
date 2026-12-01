from __future__ import annotations

from enum import Enum
from pathlib import Path

import pandas as pd
import torch


class LabelMode(Enum):
    TYPE = "type"
    INDEX = "index"


def _map_lymph_node_type(value: object) -> int:
    value_str = str(value).lower().strip()

    if value_str in ["negative"]:
        return 0
    if value_str in ["positive"]:
        return 1

    raise ValueError(f"Unknown lymph node type label: {value!r}")


def process_slides(slides: pd.DataFrame, mode: LabelMode | None = None) -> pd.DataFrame:
    mode = mode or LabelMode.TYPE
    slides_processed = slides.copy()

    if mode == LabelMode.TYPE:
        slides_processed["type_label"] = slides_processed["type"].map(
            _map_lymph_node_type
        )
    elif mode == LabelMode.INDEX:
        slides_processed["index"] = slides_processed["index"].astype(float)

    slides_processed["name"] = slides_processed["path"].apply(lambda x: Path(x).stem)

    return slides_processed


def get_label(slide_metadata: pd.Series, mode: LabelMode) -> torch.Tensor:
    if mode == LabelMode.TYPE:
        return torch.tensor(int(slide_metadata["type_label"])).long()
    if mode == LabelMode.INDEX:
        return torch.tensor(float(slide_metadata["index"])).float()

    raise ValueError(f"Unsupported label mode: {mode}")


def get_target_column(mode: LabelMode) -> str:
    if mode == LabelMode.TYPE:
        return "type_label"
    if mode == LabelMode.INDEX:
        return "index"

    raise ValueError(f"Unsupported label mode: {mode}")

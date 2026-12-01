from typing import TypedDict

from torch import Tensor


class Metadata(TypedDict):
    slide_id: str
    tile_x: int
    tile_y: int


type TileEmbeddingsInput = tuple[Tensor, Tensor, list[Metadata]]

type Output = Tensor

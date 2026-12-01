from collections.abc import Iterable

from albumentations.core.composition import TransformType
from albumentations.pytorch import ToTensorV2
from rationai.mlkit.data.datasets import MetaTiledSlides, OpenSlideTilesDataset
from torch.utils.data import Dataset

from lymph_nodes.typing import TileMetadata, TilesPredictSample


class _TransformedSlideTiles(Dataset[TilesPredictSample]):
    """Applies transforms and tensor conversions to OpenSlideTilesDataset."""

    def __init__(
        self,
        slide_tiles: OpenSlideTilesDataset,
        slide_id: str,
        transforms: TransformType | None = None,
    ) -> None:
        super().__init__()
        self.slide_tiles = slide_tiles
        self._slide_id = slide_id
        self.transforms = transforms
        self.to_tensor = ToTensorV2()

    def __len__(self) -> int:
        return len(self.slide_tiles)

    def __getitem__(self, index: int) -> TilesPredictSample:
        image = self.slide_tiles[index]
        tile_row = self.slide_tiles.tiles[index]

        metadata: TileMetadata = {
            "slide_id": self._slide_id,
            "x": int(tile_row["x"]),
            "y": int(tile_row["y"]),
        }

        if self.transforms is not None:
            image = self.transforms(image=image)["image"]

        image = self.to_tensor(image=image)["image"]

        return image, metadata


class TilesPredict(MetaTiledSlides[TilesPredictSample]):
    """Unified dataset built on top of the MetaTiledSlides architecture."""

    def __init__(
        self,
        uris: Iterable[str] | str,
        transforms: TransformType | None = None,
    ) -> None:
        self.transforms = transforms
        uris_list = [uris] if isinstance(uris, str) else list(uris)

        slides, tiles = MetaTiledSlides.load_slides_and_tiles(
            paths=[], uris=uris_list, hf_kwargs={"path": "parquet", "split": "train"}
        )

        if "tile_x" in tiles.column_names:
            tiles = tiles.rename_columns({"tile_x": "x", "tile_y": "y"})

        super().__init__(slides_and_tiles=(slides, tiles))

    def generate_datasets(self) -> Iterable[_TransformedSlideTiles]:
        for slide in self.slides:
            slide_tiles_hf = self.filter_tiles_by_slide(slide["id"])

            base_dataset = OpenSlideTilesDataset(
                slide_path=slide["path"],
                level=slide.get("level", 0),
                tile_extent_x=slide.get("tile_extent_x", 224),
                tile_extent_y=slide.get("tile_extent_y", 224),
                tiles=slide_tiles_hf,
            )

            yield _TransformedSlideTiles(
                slide_tiles=base_dataset,
                slide_id=slide["id"],
                transforms=self.transforms,
            )

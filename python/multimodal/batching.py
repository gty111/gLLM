"""Split and batch encoder inputs according to their processor's field layout."""

from dataclasses import dataclass
from typing import Literal

import torch


@dataclass(frozen=True)
class MediaField:
    mode: Literal["stack", "concat", "shared"]
    sizes: tuple[int, ...] = ()


@dataclass(frozen=True)
class MediaLayout:
    modality: str
    costs: tuple[int, ...]
    fields: dict[str, MediaField]


@dataclass
class MediaItem:
    modality: str
    cost: int
    fields: dict[str, tuple[str, torch.Tensor]]

    def compatible_with(self, other: "MediaItem") -> bool:
        if self.modality != other.modality or self.fields.keys() != other.fields.keys():
            return False
        for name, (mode, value) in self.fields.items():
            other_mode, other_value = other.fields[name]
            if mode != other_mode or value.device != other_value.device or value.dtype != other_value.dtype:
                return False
            if mode == "shared":
                if value is not other_value and (
                    value.device.type != "cpu" or not torch.equal(value, other_value)
                ):
                    return False
            elif mode == "concat":
                if value.shape[1:] != other_value.shape[1:]:
                    return False
            elif value.shape != other_value.shape:
                return False
        return True


def split_media_items(inputs: dict, layouts: list[MediaLayout]) -> list[MediaItem] | None:
    """Produce items in the model's embedding order, or use its regular path."""
    items = []
    for layout in layouts:
        count = len(layout.costs)
        parts = {}
        for name, field in layout.fields.items():
            value = inputs.get(name)
            if not isinstance(value, torch.Tensor):
                return None
            if field.mode == "shared":
                chunks = (value,) * count
            elif value.ndim == 0:
                return None
            elif field.mode == "concat":
                if len(field.sizes) != count or sum(field.sizes) != value.size(0):
                    return None
                chunks = value.split(field.sizes)
            else:
                if value.size(0) != count:
                    return None
                chunks = value.unbind()
            parts[name] = (field.mode, chunks)
        items.extend(
            MediaItem(layout.modality, cost, {
                name: (mode, chunks[index]) for name, (mode, chunks) in parts.items()
            })
            for index, cost in enumerate(layout.costs)
        )
    return items


def pack_media_items(items: list[MediaItem]) -> dict[str, torch.Tensor]:
    first = items[0]
    inputs = {}
    for name, (mode, value) in first.fields.items():
        if mode == "shared":
            inputs[name] = value
            continue
        values = [item.fields[name][1] for item in items]
        inputs[name] = torch.cat(values) if mode == "concat" else torch.stack(values)
    return inputs

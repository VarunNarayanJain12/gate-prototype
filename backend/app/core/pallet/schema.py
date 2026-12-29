"""The JSON we ask the AI for. Kept small so the page (and a person) can read it."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Layer(BaseModel):
    layer: int = Field(description="Layer number, 1 = bottom layer resting on the pallet")
    count: int = Field(description="Items in this layer, including ones hidden in the middle")
    basis: Literal["seen", "inferred"] = Field(
        description="seen = every item in the layer was visible; inferred = some were worked out from the pattern")
    note: str = Field(description="How it was counted, for example '4 along the front x 5 deep'")


class Pallet(BaseModel):
    pallet_id: int
    item_type: Literal["carton", "bucket", "mixed", "other"]
    brand: str = Field(description="Brand printed on the items, or 'not readable'")
    product: str = Field(description="Product description printed on the items, or 'not readable'")
    pack_size: str = Field(description="Pack size exactly as printed, e.g. '12x500ml', or 'not readable'")
    item_colour: str
    layers: list[Layer] = Field(description="Every layer from bottom to top, including part-filled top layers")
    visible_count: int = Field(description="Different items directly seen across all photos, each counted once")
    estimated_total: int = Field(description="All items on the pallet including hidden ones; equals the sum of layers")
    confidence: Literal["high", "medium", "low"]
    counting_notes: str = Field(description="Short reason for the total and what could make it wrong")
    stacking: str = Field(description="How the items are stacked: columns, interlocked, neat, leaning, gaps")
    wrapping: str = Field(description="Stretch wrap, tape or none")
    damage: str = Field(description="Visible damage, stains, open or crushed items, or 'none seen'")
    label_text: list[str] = Field(description="Other text readable on the items")
    pallet_base: str = Field(description="Pallet material, colour and condition")


class Analysis(BaseModel):
    summary: str = Field(description="One or two plain sentences on what the video shows")
    pallets: list[Pallet] = Field(description="Only the pallet(s) being filmed, not background stock")
    background: str = Field(description="Other stock, equipment and surroundings")
    people_visible: int = Field(description="Most people visible at once; do not describe who they are")
    other_observations: list[str]
    image_quality: str = Field(description="Blur, lighting or framing problems that affect the count")


def checks(a: Analysis) -> list[str]:
    """Arithmetic the code can verify itself, so a self-contradicting answer is never shown as clean."""
    out = []
    if not a.pallets:
        out.append("No pallet was reported.")
    for p in a.pallets:
        total = sum(x.count for x in p.layers)
        if total != p.estimated_total:
            out.append(f"Pallet {p.pallet_id}: layers add up to {total}, but the stated total is {p.estimated_total}.")
        if p.visible_count > p.estimated_total:
            out.append(f"Pallet {p.pallet_id}: visible count {p.visible_count} is more than the total {p.estimated_total}.")
    return out

"""Edit -> (mask composite) -> save -> pair record. UI-independent."""

from __future__ import annotations

from PIL import Image

from .anchors import Anchor
from .aspects import ASPECTS
from .editors import get_editor
from .imageutils import binarize_mask, composite_with_mask
from .pairs import PairRecord, PairStore


def make_pair(
    store: PairStore,
    anchor: Anchor,
    anchor_img: Image.Image,
    editor_name: str,
    aspect: str,
    instruction: str,
    mask: Image.Image | None = None,
    composite: bool = True,
    seed: int | None = None,
    notes: str = "",
) -> tuple[PairRecord, Image.Image]:
    if aspect == "null":
        instruction = instruction or ASPECTS["null"].template
    if not instruction.strip():
        raise ValueError("instruction is empty")
    mask = binarize_mask(mask, anchor_img.size) if mask is not None else None

    editor = get_editor(editor_name)
    res = editor.edit(anchor_img, instruction, mask=mask, seed=seed)
    out = res.image
    composited = False
    if mask is not None and composite:
        out = composite_with_mask(anchor_img, out, mask)
        composited = True

    rec = PairRecord(
        anchor_id=anchor.id,
        anchor_path=anchor.path,
        anchor_source_url=anchor.source_url,
        anchor_license=anchor.license,
        anchor_author=anchor.author,
        building_id=anchor.building_id,
        aspect=aspect,
        is_null_edit=(aspect == "null"),
        instruction=instruction,
        editor=editor.name,
        model_id=res.model_id,
        model_version=res.model_version,
        seed=res.seed,
        params=res.params,
        usage_restriction=res.usage_restriction,
        mask_composited=composited,
        edited_path="",
        notes=notes,
    )
    rec.edited_path, rec.edited_sha256 = store.save_image(out, f"{rec.pair_id}.png")
    if mask is not None:
        rec.mask_path, _ = store.save_image(mask, f"{rec.pair_id}_mask.png")
    store.append(rec)
    return rec, out

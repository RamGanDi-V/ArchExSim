"""Single-aspect edits used for counterfactual pairs.

Each aspect changes exactly one thing about the facade. The instruction
templates are starting points; the workbench lets you edit the text before
running. The null edit asks the editor to reproduce the image unchanged, so
the editor's own re-rendering drift can be measured on the anchor too.
"""

from __future__ import annotations

from dataclasses import dataclass

KEEP_REST = (
    " Keep everything else identical: camera viewpoint, lighting, weather, "
    "surroundings, colors, materials and all other facade elements."
)


@dataclass(frozen=True)
class Aspect:
    key: str
    label: str
    description: str
    template: str


ASPECTS: dict[str, Aspect] = {
    a.key: a
    for a in [
        Aspect(
            "position",
            "Position / layout",
            "Move or rearrange elements without changing their size, count or shape.",
            "Move the {element} to {where}." + KEEP_REST,
        ),
        Aspect(
            "size",
            "Size / proportion",
            "Change the size or proportion of one element type.",
            "Make the {element} {how} (e.g. twice as tall)." + KEEP_REST,
        ),
        Aspect(
            "count",
            "Count",
            "Add or remove instances of one element type.",
            "Change the number of {element} from {n_from} to {n_to}." + KEEP_REST,
        ),
        Aspect(
            "shape",
            "Shape",
            "Change the shape of one element type (e.g. rectangular to arched windows).",
            "Change the shape of the {element} to {shape}." + KEEP_REST,
        ),
        Aspect(
            "roof",
            "Roof",
            "Change the roof form only (open decision: include as an aspect or not).",
            "Change the roof to a {roof_type} roof." + KEEP_REST,
        ),
        Aspect(
            "material",
            "Material",
            "Change the material of one surface without changing geometry.",
            "Change the material of the {surface} to {material}." + KEEP_REST,
        ),
        Aspect(
            "null",
            "Null edit",
            "No change requested; measures the editor's own drift.",
            "Reproduce this exact image without any change.",
        ),
    ]
}


def template_for(key: str) -> str:
    return ASPECTS[key].template

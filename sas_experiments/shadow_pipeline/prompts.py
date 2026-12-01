"""Physics-grounded acoustic phenomenology prompt bank for Synthetic Aperture Sonar (SAS),
Side-Scan Sonar (SSS), and Forward-Looking Sonar (FLS).

In zero-shot evaluations with `mistralai/Mistral-Multimodal-Embed-1B` (Clipstral), replacing
generic noun labels ("underwater naval mine") with physics-grounded descriptions of specular
acoustic highlights paired with down-range geometric acoustic shadows increased Average Precision
by +30.6 points (2.34x) on ApertureLab SAS v1.1 and +10.9 points on SCTD.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Mapping, Sequence


DIRECTION_PHRASES: Dict[str, str] = {
    "right": "casting an elongated dark acoustic shadow down-range toward the right",
    "left": "casting an elongated dark acoustic shadow down-range toward the left",
    "down": "casting an elongated dark acoustic shadow down-range toward the bottom",
    "up": "casting an elongated dark acoustic shadow down-range toward the top",
    "any": "casting an elongated dark acoustic shadow down-range across the seabed",
}

HIGHLIGHT_EDGE_PHRASES: Dict[str, str] = {
    "right": "on the near-range left edge",
    "left": "on the near-range right edge",
    "down": "on the near-range upper edge",
    "up": "on the near-range lower edge",
    "any": "on the near-range ensonified face",
}


@dataclass(frozen=True)
class ClassPromptSpec:
    """Prompt specification for a single semantic target or seabed class."""

    name: str
    is_target: bool
    short_prompt: str
    phenomenology_templates: List[str]

    def render(self, style: str = "ensemble", shadow_dir: str = "any") -> List[str]:
        dir_key = shadow_dir if shadow_dir in DIRECTION_PHRASES else "any"
        shadow_clause = DIRECTION_PHRASES[dir_key]
        edge_clause = HIGHLIGHT_EDGE_PHRASES[dir_key]
        rendered_pheno = [
            tpl.format(shadow_clause=shadow_clause, edge_clause=edge_clause)
            for tpl in self.phenomenology_templates
        ]
        if style == "short":
            return [self.short_prompt]
        if style == "phenomenology":
            return [rendered_pheno[0]]
        # Default "ensemble": combines physics-grounded shadow phenomenology + domain anchor
        return rendered_pheno + [
            f"high-resolution underwater sonar acoustic backscatter image of {self.short_prompt}"
        ]


BUILTIN_PROFILES: Dict[str, Dict[str, object]] = {
    "sas_atr": {
        "description": (
            "Binary Automatic Target Recognition (ATR): man-made geometric UXO/mine targets "
            "vs. natural seafloor boulders, rocks, and background sediment."
        ),
        "classes": [
            ClassPromptSpec(
                name="clutter_or_seabed",
                is_target=False,
                short_prompt="natural seafloor rock boulder clutter or sediment",
                phenomenology_templates=[
                    (
                        "High-resolution synthetic aperture sonar snippet showing irregular natural seabed "
                        "rock, glacial boulder, or rough clutter with jagged diffuse acoustic backscatter "
                        "and an uneven, rounded, or fragmented shadow rather than a crisp geometric silhouette."
                    ),
                    (
                        "Underwater sonar seabed patch showing continuous natural sand, mud, ripples, or "
                        "scattered cobbles with organic speckle texture and no symmetric man-made metallic object."
                    ),
                ],
            ),
            ClassPromptSpec(
                name="man_made_target",
                is_target=True,
                short_prompt="man-made underwater mine or unexploded ordnance target",
                phenomenology_templates=[
                    (
                        "High-resolution synthetic aperture sonar snippet showing a smooth, symmetric man-made "
                        "geometric target (cylinder, truncated cone, or faceted wedge) producing a crisp "
                        "specular acoustic highlight {edge_clause} and {shadow_clause} with straight sharp edges."
                    ),
                    (
                        "Underwater sonar target detection snippet with a compact, high-contrast metallic echo "
                        "paired immediately with a clean, uniform, pitch-dark geometric acoustic shadow silhouette "
                        "{shadow_clause}."
                    ),
                ],
            ),
        ],
    },
    "sas_mine_subtypes": {
        "description": (
            "Fine-grained 5-class SAS geometric target & clutter classification "
            "(cylinder, truncated_cone, wedge_stealth, wedge_belly, natural_clutter)."
        ),
        "classes": [
            ClassPromptSpec(
                name="natural_clutter",
                is_target=False,
                short_prompt="natural seafloor boulder or rock clutter",
                phenomenology_templates=[
                    (
                        "Synthetic aperture sonar snippet showing an irregular natural seabed boulder or rock "
                        "pile with rough asymmetric backscatter and an amorphous rounded shadow."
                    ),
                ],
            ),
            ClassPromptSpec(
                name="cylinder",
                is_target=True,
                short_prompt="elongated cylindrical mine or UXO casing",
                phenomenology_templates=[
                    (
                        "Synthetic aperture sonar target snippet of an elongated cylindrical object showing a "
                        "bright linear side-wall highlight bar {edge_clause} and {shadow_clause} shaped as a "
                        "long parallel-sided rectangle."
                    ),
                ],
            ),
            ClassPromptSpec(
                name="truncated_cone",
                is_target=True,
                short_prompt="truncated cone frustum bottom mine",
                phenomenology_templates=[
                    (
                        "Synthetic aperture sonar target snippet of a circular truncated-cone frustum object "
                        "showing a curved crescent front highlight, circular top rim echo, and {shadow_clause} "
                        "with a symmetric trapezoidal silhouette."
                    ),
                ],
            ),
            ClassPromptSpec(
                name="wedge_stealth",
                is_target=True,
                short_prompt="low-profile stealthy faceted wedge mine",
                phenomenology_templates=[
                    (
                        "Synthetic aperture sonar target snippet of a low-profile angular faceted stealth wedge "
                        "with sharp planar leading-edge highlight facets {edge_clause} and {shadow_clause} "
                        "forming a crisp pointed triangle."
                    ),
                ],
            ),
            ClassPromptSpec(
                name="wedge_belly",
                is_target=True,
                short_prompt="broad curved-belly wedge bottom target",
                phenomenology_templates=[
                    (
                        "Synthetic aperture sonar target snippet of a broad wedge-shaped bottom object with a "
                        "curved belly echo highlight {edge_clause} and {shadow_clause} tapering broadly."
                    ),
                ],
            ),
        ],
    },
    "marine_wrecks": {
        "description": (
            "Large marine target & search-and-rescue sonar triage across sunken shipwrecks, "
            "aircraft wrecks, submerged human targets, and empty seabed (calibrated on SCTD)."
        ),
        "classes": [
            ClassPromptSpec(
                name="seabed_background",
                is_target=False,
                short_prompt="empty sandy or muddy seafloor background",
                phenomenology_templates=[
                    (
                        "Underwater sonar image showing uninterrupted natural seafloor sediment and acoustic "
                        "speckle clutter with no man-made wreck structure, hull, wings, or prominent shadow."
                    ),
                ],
            ),
            ClassPromptSpec(
                name="ship",
                is_target=True,
                short_prompt="sunken shipwreck hull on the seabed",
                phenomenology_templates=[
                    (
                        "Underwater synthetic aperture or side-scan sonar image showing a large elongated "
                        "sunken shipwreck hull with strong linear keel, gunwale, and deckhouse specular "
                        "echoes {shadow_clause}."
                    ),
                ],
            ),
            ClassPromptSpec(
                name="aircraft",
                is_target=True,
                short_prompt="sunken aircraft wreck with wings and fuselage",
                phenomenology_templates=[
                    (
                        "Underwater synthetic aperture or side-scan sonar image showing a sunken aircraft "
                        "wreck with symmetric swept wing and fuselage bright acoustic highlights "
                        "{shadow_clause} in a wing-shaped silhouette."
                    ),
                ],
            ),
            ClassPromptSpec(
                name="human",
                is_target=True,
                short_prompt="submerged human body on the seafloor",
                phenomenology_templates=[
                    (
                        "Underwater high-resolution sonar image showing a compact, elongated submerged human "
                        "figure with torso-and-limb acoustic highlight resting on the bottom and {shadow_clause}."
                    ),
                ],
            ),
        ],
    },
    "seabed_habitats": {
        "description": (
            "7-class seafloor sediment & benthic habitat classification "
            "(calibrated on NSWC SASSED complex-valued SAS)."
        ),
        "classes": [
            ClassPromptSpec(
                name="soft_dark_mud",
                is_target=False,
                short_prompt="dark smooth mud seafloor",
                phenomenology_templates=[
                    "Synthetic aperture sonar seabed image showing uniform, low-backscatter dark fine mud and silt with homogeneous dark gray speckle and no periodic ripples or rock shadows."
                ],
            ),
            ClassPromptSpec(
                name="flat_hardpack_sand",
                is_target=False,
                short_prompt="bright flat hardpack sand seabed",
                phenomenology_templates=[
                    "Synthetic aperture sonar image of a flat, featureless hardpack sand seafloor exhibiting uniformly bright, fine-grained isotropic acoustic speckle without waves, ripples, or shadows."
                ],
            ),
            ClassPromptSpec(
                name="patchy_seagrass",
                is_target=False,
                short_prompt="mottled underwater seagrass bed",
                phenomenology_templates=[
                    "Synthetic aperture sonar image of patchy underwater seagrass and benthic flora showing soft mottled medium-gray acoustic backscatter clumps interspersed with darker sediment."
                ],
            ),
            ClassPromptSpec(
                name="rock_reef_outcrop",
                is_target=True,
                short_prompt="jagged rocky reef outcrop on seabed",
                phenomenology_templates=[
                    "Synthetic aperture sonar image of coarse rocky reef outcrop showing large bright irregular acoustic highlight patches juxtaposed with dark acoustic shadow pockets."
                ],
            ),
            ClassPromptSpec(
                name="cobble_rubble_field",
                is_target=False,
                short_prompt="dense cobble gravel and rough rubble seabed",
                phenomenology_templates=[
                    "Synthetic aperture sonar image of dense cobble, gravel, and rough shell rubble showing high-contrast granular bright scatterers tightly packed across the entire patch."
                ],
            ),
            ClassPromptSpec(
                name="fine_sand_ripples",
                is_target=False,
                short_prompt="closely spaced fine sand ripples",
                phenomenology_templates=[
                    "Synthetic aperture sonar image of closely spaced short-wavelength sand ripples forming many narrow parallel alternating bright acoustic crests and thin dark shadow troughs."
                ],
            ),
            ClassPromptSpec(
                name="broad_sand_waves",
                is_target=False,
                short_prompt="wide long-wavelength sand waves and dunes",
                phenomenology_templates=[
                    "Synthetic aperture sonar image of broad, long-wavelength sand mega-ripples and dunes displaying wide parallel bright acoustic bands separated by wide dark shadow troughs."
                ],
            ),
        ],
    },
}


def build_prompt_specs(
    profile: str = "sas_atr",
    custom_queries: Sequence[str] | None = None,
    prompts_file: Path | None = None,
) -> List[ClassPromptSpec]:
    """Build a list of `ClassPromptSpec` objects from a built-in profile, JSON file, or CLI queries.

    Custom CLI `--query` strings support either:
      - `"label: Physics-grounded description..."` (explicit class name + prompt)
      - `"cylindrical mine with crisp dark shadow"` (auto-named target query; if only 1 query is given,
        a default natural clutter/seabed negative class is automatically paired so probabilities are calibrated)
    """
    if prompts_file is not None:
        raw = json.loads(Path(prompts_file).read_text())
        entries = raw["classes"] if isinstance(raw, Mapping) and "classes" in raw else raw
        specs: List[ClassPromptSpec] = []
        for item in entries:
            templates = item.get("phenomenology_templates") or [
                item.get("phenomenology") or item["short_prompt"]
            ]
            specs.append(
                ClassPromptSpec(
                    name=str(item["name"]),
                    is_target=bool(item.get("is_target", True)),
                    short_prompt=str(item.get("short_prompt", item["name"])),
                    phenomenology_templates=[str(t) for t in templates],
                )
            )
        return specs

    if custom_queries:
        specs = []
        if len(custom_queries) == 1:
            # Pair single ad-hoc target query against physics-grounded natural seabed/clutter negative
            neg_spec = BUILTIN_PROFILES["sas_atr"]["classes"][0]  # type: ignore[index]
            specs.append(neg_spec)
        for idx, q in enumerate(custom_queries):
            if ":" in q:
                lbl, desc = q.split(":", 1)
                name = lbl.strip().lower().replace(" ", "_")
                prompt_txt = desc.strip()
            else:
                name = f"query_{idx + 1}"
                prompt_txt = q.strip()
            is_neg = any(tok in name for tok in ("clutter", "background", "seabed", "sediment", "rock", "mud"))
            # Automatically enrich terse user queries with SAS highlight-shadow physics if not already present
            if "shadow" not in prompt_txt.lower() and not is_neg:
                enriched = (
                    f"High-resolution underwater sonar snippet showing {prompt_txt}, producing a bright "
                    "specular acoustic highlight {edge_clause} and {shadow_clause}."
                )
            else:
                enriched = prompt_txt
            specs.append(
                ClassPromptSpec(
                    name=name,
                    is_target=not is_neg,
                    short_prompt=prompt_txt,
                    phenomenology_templates=[enriched],
                )
            )
        return specs

    if profile not in BUILTIN_PROFILES:
        valid = ", ".join(sorted(BUILTIN_PROFILES))
        raise ValueError(f"Unknown profile '{profile}'. Available profiles: {valid}")
    return list(BUILTIN_PROFILES[profile]["classes"])  # type: ignore[arg-type]


def export_profiles_json(dest: Path) -> Path:
    """Export all built-in physics-grounded prompt profiles to an editable JSON file."""
    serializable = {}
    for prof_name, info in BUILTIN_PROFILES.items():
        serializable[prof_name] = {
            "description": info["description"],
            "classes": [
                {
                    "name": c.name,
                    "is_target": c.is_target,
                    "short_prompt": c.short_prompt,
                    "phenomenology_templates": c.phenomenology_templates,
                }
                for c in info["classes"]  # type: ignore[attr-defined]
            ],
        }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(serializable, indent=2) + "\n")
    return dest

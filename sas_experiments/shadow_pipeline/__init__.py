"""Portable Physics-Grounded SAS Shadow-Prompt Pipeline (`shadow_pipeline`)."""

from .engine import (
    CLIPSTRAL_MODEL_ID,
    ClipstralBackend,
    PipelineConfig,
    SASShadowPromptPipeline,
    auto_select_device_and_dtype,
    resolve_hf_token,
)
from .preprocess import (
    CandidateShadowROI,
    LoadedSonarScene,
    build_multichannel_sas_rgb,
    calibrate_complex_sas_to_u8,
    draw_detections_overlay,
    estimate_shadow_direction,
    load_sonar_scenes,
    make_subaperture_looks,
    propose_highlight_shadow_rois,
)
from .prompts import (
    BUILTIN_PROFILES,
    ClassPromptSpec,
    build_prompt_specs,
    export_profiles_json,
)

__all__ = [
    "BUILTIN_PROFILES",
    "CLIPSTRAL_MODEL_ID",
    "CandidateShadowROI",
    "ClassPromptSpec",
    "ClipstralBackend",
    "LoadedSonarScene",
    "PipelineConfig",
    "SASShadowPromptPipeline",
    "auto_select_device_and_dtype",
    "build_multichannel_sas_rgb",
    "build_prompt_specs",
    "calibrate_complex_sas_to_u8",
    "draw_detections_overlay",
    "estimate_shadow_direction",
    "export_profiles_json",
    "load_sonar_scenes",
    "make_subaperture_looks",
    "propose_highlight_shadow_rois",
    "resolve_hf_token",
]

from __future__ import annotations

import asyncio
import base64
import math
import os
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import cv2
import numpy as np
from PIL import Image

from core.batch_coordinator import BatchRequestCoordinator
from core.caching import get_cache
from core.config import MangaTranslatorConfig, PreprocessingConfig, RenderingConfig
from core.scaling import scale_font_size, scale_length, scale_scalar
from core.terminology import default_glossary_path, load_terms
from core.validation import validate_config
from utils.archive import copy_comic_info
from utils.exceptions import (
    CancellationError,
    CleaningError,
    FontError,
    ImageProcessingError,
    RenderingError,
    TranslationError,
    ValidationError,
)
from utils.logging import log_message
from utils.path_list import record_failed_images, resolve_source_path

from .component_order_debug import (
    ENABLE_COMPONENT_ORDER_DEBUG,
    write_component_order_debug,
)
from .image.cleaning import clean_speech_bubbles, retry_cleaning_with_otsu
from .image.detection import detect_panels, detect_speech_bubbles
from .image.image_utils import (
    convert_image_to_target_mode,
    cv2_to_pil,
    estimate_glyph_size,
    pil_to_cv2,
    resize_to_max_side,
    save_image_with_compression,
    upscale_image,
    upscale_image_to_dimension,
)
from .image.page_glyph_map import PageGlyphMap
from .image.sorting import sort_bubbles_by_reading_order
from .image.strip_splitting import TARGET_RATIO as STRIP_TARGET_RATIO
from .image.strip_splitting import find_cut_rows
from .image.tilt_detection import compute_effective_tilt_angle
from .ml.model_manager import get_model_manager
from .outside_text_processor import (
    finish_outside_text_work,
    paint_pending_osb_fill,
    paint_pending_osb_fills,
    prepare_outside_text_work,
    process_outside_text,
)
from .services.translation import (
    _pair_context_lines,
    call_translation_api_batch,
    prepare_bubble_images_for_translation,
)
from .text.font_manager import find_font_variants, get_cap_height_ratio
from .text.placeholders import generate_test_placeholders
from .text.text_processing import supports_long_word_breaking
from .text.text_renderer import render_text_skia

if TYPE_CHECKING:
    from utils.cancellation import CancellationManager


PREVIOUS_CONTEXT_CACHE_MAX_SIZE = 32
NATURAL_SORT_TOKEN_RE = re.compile(r"(\d+)")
# Translated cap height relative to the measured original lettering. CJK glyphs fill the em
# box and their translations run longer, so professional lettering sits near 0.71 of it.
# Other scripts are measured at about cap height already, so they are matched as is.
# Mongolian letters have a lower cap-height than CJK glyphs. Keep translated
# lettering visually close to the source instead of making short lines tiny.
AUTO_FONT_CJK_GLYPH_RATIO = 0.82
AUTO_FONT_CJK_LANGUAGE_PREFIXES = ("japanese", "korean", "chinese")
# Source glyph segmentation measures the solid ink body and excludes antialiasing,
# while the renderer sizes the full font em.  A small visual correction keeps the
# translated capitals as prominent as the original comic lettering.
AUTO_FONT_VISUAL_BOOST = 1.15
# Typical translated cap height on a 1 MP page, assumed when a page has no measurable text
AUTO_FONT_TYPICAL_CAP_HEIGHT = 13.0
# Ink parts at which one bubble's measurement is fully trusted. Bubbles with fewer count for
# less, and a page that cannot reach it in total (e.g. a lone "..." bubble) is unmeasurable.
AUTO_FONT_TRUSTED_INK_PARTS = 10
# Translation errors that fail the page instead of leaving error text in its bubbles.
# utils/endpoints/_http.py words its errors to match these.
CRITICAL_TRANSLATION_ERRORS = (
    "429",
    "rate limit",
    "rate-limit",
    "auth",
    "unauthorized",
    "forbidden",
    "payment",
    "quota",
    "empty response",
    "api failed",
)
INVALID_TRANSLATION_VALUES = {"[OCR FAILED]", "[Empty response / no content]"}


def _page_glyph_size(
    page_image: np.ndarray, bubbles_info: list[dict[str, Any]], full_width: bool
) -> float | None:
    """Typical original lettering size across the page's speech bubbles, None if unmeasurable."""
    gray = (
        page_image
        if page_image.ndim == 2
        else cv2.cvtColor(page_image, cv2.COLOR_BGR2GRAY)
    )
    measured = []
    for info in bubbles_info:
        mask = info.get("mask")
        if mask is None:
            continue
        size_and_parts = estimate_glyph_size(gray, info["bbox"], mask, full_width)
        if size_and_parts:
            size, parts = size_and_parts
            measured.append((size, min(parts, AUTO_FONT_TRUSTED_INK_PARTS)))
    total_weight = sum(weight for _, weight in measured)
    if total_weight < AUTO_FONT_TRUSTED_INK_PARTS:
        return None

    # Weighted median, so ellipses and shouts in a few giant strokes are outvoted
    measured.sort()
    weight_so_far = 0
    for i, (size, weight) in enumerate(measured):
        weight_so_far += weight
        if weight_so_far * 2 > total_weight:
            return size
        if weight_so_far * 2 == total_weight:
            return (size + measured[i + 1][0]) / 2


def _resolve_main_max_font(
    config: MangaTranslatorConfig,
    page_image: np.ndarray,
    bubbles_info: list[dict[str, Any]],
    min_font: int,
    max_font: int,
    processing_scale: float,
    strip_glyph_size: list[float] | None,
    verbose: bool,
) -> int:
    """Speech bubble max font size, lowered to the auto size when that is enabled."""
    if not config.rendering.auto_font_size:
        return max_font

    cjk_source = config.translation.input_language.lower().startswith(
        AUTO_FONT_CJK_LANGUAGE_PREFIXES
    )
    if strip_glyph_size:
        glyph_size = strip_glyph_size[0]
    else:
        glyph_size = _page_glyph_size(page_image, bubbles_info, cjk_source)
        if glyph_size is not None and strip_glyph_size is not None:
            strip_glyph_size.append(glyph_size)

    if glyph_size is None:
        cap_height = AUTO_FONT_TYPICAL_CAP_HEIGHT * processing_scale
    else:
        cap_height = glyph_size * (AUTO_FONT_CJK_GLYPH_RATIO if cjk_source else 1.0)
    regular_font_path = find_font_variants(config.rendering.font_dir, verbose=verbose)[
        "regular"
    ]
    auto_max = round(
        AUTO_FONT_VISUAL_BOOST
        * cap_height
        / get_cap_height_ratio(str(regular_font_path))
    )
    auto_max = max(min_font, min(max_font, auto_max))
    log_message(f"Auto font size: {auto_max}", verbose=verbose)
    return auto_max


def _should_overlap_llm_with_inpaint(config: MangaTranslatorConfig) -> bool:
    return (
        bool(getattr(config, "overlap_llm_with_inpaint", False))
        and not config.cleaning_only
        and not getattr(config, "test_mode", False)
    )


def _inpaints_colored_bubbles(config: MangaTranslatorConfig) -> bool:
    """Colored bubbles are inpainted with the OSB inpainting model, so only while OSB
    text removal is enabled."""
    return config.cleaning.inpaint_colored_bubbles and config.outside_text.enabled


def _clean_speech_bubbles_for_page(
    pil_image_processed: Image.Image,
    bubble_data: list[dict[str, Any]],
    config: MangaTranslatorConfig,
    device,
    processing_scale: float,
    verbose: bool,
    fallback_cv_image: np.ndarray,
    glyph_map: PageGlyphMap | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Clean bubbles (including optional colored-bubble Flux). Returns (cv_image, info)."""
    try:
        use_otsu = config.cleaning.use_otsu_threshold
        if _inpaints_colored_bubbles(config):
            log_message(
                "Flux inpainting enabled for colored bubbles",
                verbose=verbose,
            )

        cleaned_image_cv, processed_bubbles_info = clean_speech_bubbles(
            pil_image_processed,
            config.yolo_model_path,
            config.detection.confidence,
            pre_computed_detections=bubble_data,
            device=device,
            thresholding_value=config.cleaning.thresholding_value,
            use_otsu_threshold=use_otsu,
            auto_threshold=config.cleaning.auto_threshold,
            roi_shrink_px=config.cleaning.roi_shrink_px,
            verbose=verbose,
            processing_scale=processing_scale,
            conjoined_confidence=config.detection.conjoined_confidence,
            inpaint_colored_bubbles=_inpaints_colored_bubbles(config),
            flux_hf_token=config.outside_text.huggingface_token,
            flux_num_inference_steps=config.outside_text.flux_num_inference_steps,
            flux_residual_diff_threshold=config.outside_text.flux_residual_diff_threshold,
            flux_seed=config.outside_text.seed,
            osb_text_verification=config.detection.use_osb_text_verification,
            osb_text_hf_token=config.outside_text.huggingface_token,
            inpaint_method=config.outside_text.inpainting_method,
            flux_backend=config.outside_text.flux_backend,
            flux_low_vram=config.outside_text.flux_low_vram,
            flux_sdnq_quant=config.outside_text.flux_sdnq_quant,
            flux_sdcpp_cache_mode=config.outside_text.flux_sdcpp_cache_mode,
            flux_sdcpp_diffusion_quant=config.outside_text.flux_sdcpp_diffusion_quant,
            flux_sdcpp_text_encoder_quant=config.outside_text.flux_sdcpp_text_encoder_quant,
            flux_luminance_correction=config.outside_text.flux_luminance_correction,
            flux_upscale_small_crops=config.outside_text.flux_upscale_small_crops,
            bubble_detector_model=config.detection.bubble_detector_model,
            request_coordinator=getattr(config, "request_coordinator", None),
            flux_preserve_art=config.outside_text.flux_preserve_art,
            glyph_map=glyph_map,
        )
        return cleaned_image_cv, processed_bubbles_info
    except CleaningError as e:
        log_message(f"Cleaning failed: {e}", always_print=True)
        return fallback_cv_image.copy(), []
    except CancellationError:
        raise
    except Exception as e:
        log_message(f"Error during cleaning: {e}", always_print=True)
        return fallback_cv_image.copy(), []


def _natural_text_sort_key(text: str) -> tuple[tuple[int, int | str, str], ...]:
    return tuple(
        (0, int(part), part) if part.isdigit() else (1, part.lower(), part)
        for part in NATURAL_SORT_TOKEN_RE.split(text)
        if part
    )


def natural_path_sort_key(path: Path):
    return tuple(_natural_text_sort_key(part) for part in path.parts)


def get_image_encoding_params(pil_image_format: str | None) -> tuple[str, str]:
    """Returns (mime_type, cv2_ext) for a given PIL image format."""
    if pil_image_format and pil_image_format.upper() == "PNG":
        return "image/png", ".png"
    return "image/jpeg", ".jpg"


def _normalize_context_image_mode(
    image: Image.Image,
    mime_type: str,
    verbose: bool = False,
) -> Image.Image:
    if mime_type == "image/jpeg":
        if image.mode in ("RGBA", "LA"):
            background = Image.new("RGB", image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[-1])
            return background
        if image.mode != "RGB":
            log_message(
                f"Converting {image.mode} previous context image to RGB",
                verbose=verbose,
            )
            return image.convert("RGB")
        return image

    if image.mode not in ("RGB", "RGBA", "L"):
        log_message(
            f"Converting {image.mode} previous context image to RGBA",
            verbose=verbose,
        )
        return image.convert("RGBA")
    return image


def _encode_context_image(
    image: Image.Image, config: MangaTranslatorConfig, cv2_ext: str
) -> str:
    """Resize a page for LLM context per the context upscale setting, base64-encoded."""
    verbose = config.verbose
    # processing_scale is intentionally not used for context_image_max_side_pixels
    max_side = scale_length(
        config.translation.context_image_max_side_pixels,
        None,
        minimum=512,
        maximum=4096,
    )
    upscale_method = "none" if config.test_mode else config.translation.upscale_method

    if upscale_method in ("model", "model_lite"):
        model_manager = get_model_manager()
        if upscale_method == "model":
            upscale_model = model_manager.load_upscale(verbose=verbose)
        else:
            upscale_model = model_manager.load_upscale_lite(verbose=verbose)
        image = upscale_image_to_dimension(
            upscale_model,
            image,
            max_side,
            config.device,
            "max",
            upscale_method,
            verbose,
        )
        image = resize_to_max_side(image, max_side, verbose=verbose)
        model_manager.clear_cache()
    elif upscale_method == "lanczos":
        image = resize_to_max_side(image, max_side, verbose=verbose, antiring=True)

    is_success, buffer = cv2.imencode(cv2_ext, pil_to_cv2(image))
    if not is_success:
        raise ImageProcessingError(f"Context image encoding to {cv2_ext} failed")
    return base64.b64encode(buffer).decode("utf-8")


def _encode_previous_context_source_page(
    image_path: Path,
    config: MangaTranslatorConfig,
    verbose: bool = False,
) -> dict[str, str] | None:
    try:
        with Image.open(image_path) as source_image:
            image_format = source_image.format
            mime_type, cv2_ext = get_image_encoding_params(image_format)
            context_image_pil = _normalize_context_image_mode(
                source_image.copy(),
                mime_type,
                verbose,
            )
        return {
            "mime_type": mime_type,
            "data": _encode_context_image(context_image_pil, config, cv2_ext),
        }
    except Exception as e:
        log_message(
            f"Warning: Failed to encode previous context image {image_path}: {e}",
            always_print=True,
        )
        return None


def _previous_context_cache_key(
    image_path: Path,
    config: MangaTranslatorConfig,
) -> tuple[Any, ...]:
    stat = image_path.stat()
    context_upscale_method = (
        "none" if config.test_mode else config.translation.upscale_method
    )
    return (
        str(image_path.resolve()),
        stat.st_mtime_ns,
        stat.st_size,
        config.translation.context_image_max_side_pixels,
        context_upscale_method,
    )


def _get_cached_previous_context_image(
    image_path: Path,
    config: MangaTranslatorConfig,
    context_cache: OrderedDict | None,
    context_cache_lock: "threading.Lock | None",
) -> dict[str, str] | None:
    verbose = config.verbose
    if context_cache is None:
        return _encode_previous_context_source_page(image_path, config, verbose)

    try:
        cache_key = _previous_context_cache_key(image_path, config)
    except Exception:
        return _encode_previous_context_source_page(image_path, config, verbose)

    if context_cache_lock:
        with context_cache_lock:
            cached = context_cache.get(cache_key)
            if cached is not None:
                context_cache.move_to_end(cache_key)
                return cached

    encoded = _encode_previous_context_source_page(image_path, config, verbose)
    if encoded is None:
        return None

    if context_cache_lock:
        with context_cache_lock:
            context_cache[cache_key] = encoded
            context_cache.move_to_end(cache_key)
            while len(context_cache) > PREVIOUS_CONTEXT_CACHE_MAX_SIZE:
                context_cache.popitem(last=False)
    return encoded


def _build_previous_context_images(
    image_files: list[Path],
    image_index: int,
    config: MangaTranslatorConfig,
    context_cache: OrderedDict | None = None,
    context_cache_lock: "threading.Lock | None" = None,
) -> list[dict[str, str]]:
    if not getattr(config.translation, "send_full_page_context", False):
        return []
    if getattr(config.translation, "ocr_method", "LLM") != "LLM":
        return []

    requested_count = int(
        getattr(config.translation, "previous_context_image_count", 0) or 0
    )
    if requested_count <= 0:
        return []

    start_index = max(0, image_index - requested_count)
    previous_paths = image_files[start_index:image_index]
    previous_images = []
    for previous_path in previous_paths:
        encoded = _get_cached_previous_context_image(
            previous_path,
            config,
            context_cache,
            context_cache_lock,
        )
        if encoded is not None:
            previous_images.append(encoded)
    return previous_images


def _build_previous_context_texts(
    image_files: list[Path],
    image_index: int,
    config: MangaTranslatorConfig,
    ocr_text_history: dict[Path, list[str]] | None = None,
    ocr_text_history_lock: "threading.Lock | None" = None,
) -> list[list[str]]:
    """Collect OCR transcripts from up to N already-processed prior pages.

    Parallel callers that require deterministic prior-page text context should
    wait for the required previous pages before calling this helper.
    """
    requested_count = int(
        getattr(config.translation, "previous_context_text_count", 0) or 0
    )
    if requested_count <= 0 or ocr_text_history is None:
        return []

    start_index = max(0, image_index - requested_count)
    previous_paths = image_files[start_index:image_index]
    if not previous_paths:
        return []

    previous_texts: list[list[str]] = []
    if ocr_text_history_lock is not None:
        with ocr_text_history_lock:
            for previous_path in previous_paths:
                texts = ocr_text_history.get(previous_path)
                if texts:
                    previous_texts.append(list(texts))
    else:
        for previous_path in previous_paths:
            texts = ocr_text_history.get(previous_path)
            if texts:
                previous_texts.append(list(texts))
    return previous_texts


def _resolve_pre_upscale_factor(
    pre_cfg: PreprocessingConfig | None,
    verbose: bool = False,
) -> float:
    if pre_cfg is None or not pre_cfg.enabled:
        return 1.0

    factor = max(1.0, min(float(pre_cfg.factor or 1.0), 8.0))
    if factor <= 1.01:
        return 1.0

    log_message(f"Initial upscaling enabled: {factor:.2f}x", verbose=verbose)
    return factor


def _apply_pre_upscale_if_needed(
    image: Image.Image,
    config: MangaTranslatorConfig,
    verbose: bool = False,
) -> tuple[Image.Image, float]:
    factor = _resolve_pre_upscale_factor(
        getattr(config, "preprocessing", None), verbose
    )
    if factor == 1.0:
        return image, 1.0

    # Use the output upscale model setting for initial upscaling as well
    model_type = (
        getattr(config.output, "image_upscale_model", "model_lite")
        if hasattr(config, "output")
        else "model_lite"
    )
    upscaled = upscale_image(image, factor, model_type=model_type, verbose=verbose)
    return upscaled, factor


def _detect_strip_text_rows(
    crop: Image.Image, image_path: Path, config: MangaTranslatorConfig
) -> list[tuple[int, int]]:
    """Row ranges occupied by bubbles and text in a strip crop, for choosing cut rows."""
    bubbles, text_free_boxes = detect_speech_bubbles(
        image_path,
        config.yolo_model_path,
        config.detection.confidence,
        verbose=config.verbose,
        device=config.device,
        conjoined_detection=config.detection.conjoined_detection,
        conjoined_confidence=config.detection.conjoined_confidence,
        image_override=crop,
        bubble_detector_model=config.detection.bubble_detector_model,
    )
    boxes = [bubble["bbox"] for bubble in bubbles] + list(text_free_boxes)
    return [(int(box[1]), int(box[3])) for box in boxes]


def _translate_strip(
    image_path: Path,
    strip: Image.Image,
    cut_rows: list[int],
    config: MangaTranslatorConfig,
    output_path: str | Path | None,
    target_mode: str,
    cancellation_manager: Optional["CancellationManager"],
    previous_context_images: list[dict[str, str]],
    previous_context_texts: list[list[str]],
    previous_context_texts_provider: Callable[[], list[list[str]]] | None,
    ocr_texts_out: list[str] | None,
    empty_bubbles_out: list | None = None,
) -> Image.Image:
    """Translate a long strip section by section and stitch the results back together."""
    start_time = time.time()
    width, height = strip.size
    bounds = [0, *cut_rows, height]
    log_message(
        f"Long strip ({width}x{height}): splitting into {len(bounds) - 1} sections "
        f"at rows {cut_rows}",
        always_print=True,
    )

    section_config = replace(
        config,
        preprocessing=replace(config.preprocessing, split_long_strips=False),
    )
    if config.preprocessing.auto_scale:
        # Section heights vary, so scaling each by its own area would change font sizes
        # and kernels from one section to the next. All share a nominal section's scale.
        pre_upscale = _resolve_pre_upscale_factor(config.preprocessing)
        section_config = replace(
            section_config,
            processing_scale=math.sqrt(STRIP_TARGET_RATIO) * width * pre_upscale / 1000,
            preprocessing=replace(section_config.preprocessing, auto_scale=False),
        )
    # Sections of one image are one page to the reader, so they always share context.
    context_count = max(
        int(getattr(config.translation, "previous_context_text_count", 0) or 0), 1
    )
    section_texts: list[list[str]] = []
    strip_glyph_size: list[float] = []

    def context_texts() -> list[list[str]]:
        incoming = (
            previous_context_texts_provider()
            if previous_context_texts_provider is not None
            else previous_context_texts
        )
        return [*(incoming or []), *section_texts][-context_count:]

    sections: list[Image.Image] = []
    # Open image handles can outlive a section on Windows and block directory removal.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
        for index, (top, bottom) in enumerate(pairwise(bounds)):
            log_message(
                f"Processing section {index + 1}/{len(bounds) - 1} (rows {top}-{bottom})",
                always_print=True,
            )
            section_path = Path(temp_dir) / f"{image_path.stem}_section{index + 1}.png"
            strip.crop((0, top, width, bottom)).save(section_path)
            texts: list[str] = []
            section = translate_and_render(
                section_path,
                section_config,
                cancellation_manager=cancellation_manager,
                previous_context_images=previous_context_images,
                previous_context_texts_provider=context_texts,
                ocr_texts_out=texts,
                strip_glyph_size=strip_glyph_size,
                empty_bubbles_out=empty_bubbles_out,
            )
            sections.append(_as_mode(section, target_mode))
            if texts:
                section_texts.append(texts)
                if ocr_texts_out is not None:
                    ocr_texts_out.extend(texts)

    stitched = Image.new(
        target_mode, (sections[0].width, sum(section.height for section in sections))
    )
    offset = 0
    for section in sections:
        stitched.paste(section, (0, offset))
        offset += section.height

    if output_path:
        save_image_with_compression(
            stitched,
            output_path,
            jpeg_quality=config.output.jpeg_quality,
            png_compression=config.output.png_compression,
            verbose=config.verbose,
        )

    log_message(
        f"Strip processing completed in {time.time() - start_time:.2f}s",
        always_print=True,
    )
    return stitched


class _RenderSizes(NamedTuple):
    """Font sizes and paddings scaled to the page, named as generate_test_placeholders takes them."""

    main_min_font: int
    main_max_font: int
    osb_min_font: int
    osb_max_font: int
    padding_pixels: float
    osb_padding_pixels: float
    osb_outline_ratio: float


def _scaled_render_sizes(
    config: MangaTranslatorConfig, processing_scale: float
) -> _RenderSizes:
    main_min_font = scale_font_size(
        config.rendering.min_font_size, processing_scale, minimum=4, maximum=256
    )
    osb_min_font = scale_font_size(
        config.outside_text.osb_min_font_size,
        processing_scale,
        minimum=4,
        maximum=512,
    )
    return _RenderSizes(
        main_min_font=main_min_font,
        main_max_font=scale_font_size(
            config.rendering.max_font_size,
            processing_scale,
            minimum=main_min_font,
            maximum=384,
        ),
        osb_min_font=osb_min_font,
        osb_max_font=scale_font_size(
            config.outside_text.osb_max_font_size,
            processing_scale,
            minimum=osb_min_font,
            maximum=640,
        ),
        padding_pixels=scale_scalar(
            config.rendering.padding_pixels,
            processing_scale,
            minimum=1.0,
            maximum=80.0,
        ),
        osb_padding_pixels=scale_scalar(
            config.outside_text.osb_padding_pixels,
            processing_scale,
            minimum=1.0,
            maximum=80.0,
        ),
        osb_outline_ratio=config.outside_text.osb_outline_ratio,
    )


def _raise_if_cancelled(cancellation_manager: Optional["CancellationManager"]) -> None:
    if cancellation_manager and cancellation_manager.is_cancelled():
        raise CancellationError("Process cancelled by user.")


def _as_mode(image: Image.Image, mode: str) -> Image.Image:
    return image if image.mode == mode else image.convert(mode)


def _open_source_image(image_path: Path) -> Image.Image:
    try:
        return Image.open(image_path)
    except FileNotFoundError:
        log_message(f"Error: Input image not found at {image_path}", always_print=True)
        raise
    except Exception as e:
        log_message(f"Error opening image {image_path}: {e}", always_print=True)
        raise


def _resolve_target_mode(
    config: MangaTranslatorConfig, image_path: Path, output_path: str | Path | None
) -> str:
    """RGB for JPEG output, RGBA for PNG, WEBP, and other formats in auto mode."""
    desired_format = config.output.output_format
    output_ext = (
        Path(output_path).suffix.lower() if output_path else image_path.suffix.lower()
    )
    if desired_format == "jpeg" or (
        desired_format == "auto" and output_ext in (".jpg", ".jpeg")
    ):
        return "RGB"
    return "RGBA"


def _resolve_processing_scale(
    image: Image.Image, config: MangaTranslatorConfig
) -> float:
    """Scale relative to a 1 MP page when auto scale is on, else the configured scale."""
    if not config.preprocessing.auto_scale:
        return config.processing_scale
    width, height = image.size
    processing_scale = math.sqrt((width * height) / 1_000_000)
    log_message(
        f"Dynamic processing scale: {processing_scale:.2f}x", verbose=config.verbose
    )
    return processing_scale


def _finish_page(
    image: Image.Image,
    config: MangaTranslatorConfig,
    output_path: str | Path | None,
    target_mode: str,
    start_time: float,
) -> Image.Image:
    """Apply the optional final upscale and save the page if an output path is given."""
    verbose = config.verbose
    if config.output.upscale_final_image:
        log_message("Upscaling final image...", verbose=verbose, always_print=True)
        image = upscale_image(
            image,
            config.output.image_upscale_factor,
            model_type=config.output.image_upscale_model,
            verbose=verbose,
        )

    if output_path:
        if image.mode != target_mode:
            log_message(f"Converting final image to {target_mode}", verbose=verbose)
            image = image.convert(target_mode)
        try:
            save_image_with_compression(
                image,
                output_path,
                jpeg_quality=config.output.jpeg_quality,
                png_compression=config.output.png_compression,
                verbose=verbose,
            )
        except ImageProcessingError as e:
            log_message(f"Failed to save image: {e}", always_print=True)
            raise

    log_message(
        f"Processing completed in {time.time() - start_time:.2f}s", always_print=True
    )
    return image


def _detect_page_bubbles(
    image_path: Path, image: Image.Image, config: MangaTranslatorConfig
) -> tuple[list[dict[str, Any]], list]:
    """Returns (bubbles, text-free boxes), both empty if detection fails."""
    log_message("Detecting speech bubbles...", verbose=config.verbose)
    try:
        return detect_speech_bubbles(
            image_path,
            config.yolo_model_path,
            config.detection.confidence,
            verbose=config.verbose,
            device=config.device,
            seg_model=config.detection.seg_model,
            conjoined_detection=config.detection.conjoined_detection,
            conjoined_confidence=config.detection.conjoined_confidence,
            image_override=image,
            osb_enabled=config.outside_text.enabled,
            osb_text_verification=config.detection.use_osb_text_verification,
            osb_text_hf_token=config.outside_text.huggingface_token,
            bubble_detector_model=config.detection.bubble_detector_model,
        )
    except Exception as e:
        log_message(f"Error during detection: {e}", always_print=True)
        return [], []


def _detect_page_panels(
    image_path: Path, image: Image.Image, config: MangaTranslatorConfig
) -> tuple[list | None, list | None]:
    """Returns (panels for reading order, panels for the component order debug output)."""
    if not (config.detection.use_panel_sorting or ENABLE_COMPONENT_ORDER_DEBUG):
        return None, None

    verbose = config.verbose
    try:
        log_message("Detecting panels...", verbose=verbose)
        debug_panels = detect_panels(
            image_path,
            confidence=config.detection.panel_confidence,
            device=config.device,
            verbose=verbose,
            image_override=image,
        )
        if debug_panels:
            log_message(f"Detected {len(debug_panels)} panels", always_print=True)
        else:
            log_message("No panels detected", verbose=verbose)
    except Exception as e:
        log_message(
            f"Panel detection failed: {e}. Using global sorting.", always_print=True
        )
        debug_panels = None

    panels = debug_panels if config.detection.use_panel_sorting else None
    return panels, debug_panels


def _encode_full_page_context(
    image: Image.Image, config: MangaTranslatorConfig, cv2_ext: str
) -> str | None:
    try:
        encoded = _encode_context_image(image, config, cv2_ext)
    except Exception as e:
        log_message(
            f"Warning: Failed to encode full image context: {e}", always_print=True
        )
        return None
    log_message("Encoded full image for context", verbose=config.verbose)
    return encoded


def _clean_page(
    image: Image.Image,
    bubble_data: list[dict[str, Any]],
    config: MangaTranslatorConfig,
    processing_scale: float,
    target_mode: str,
    glyph_map: PageGlyphMap | None = None,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """Returns (page with bubbles cleaned, in target_mode, per-bubble cleaning info).

    `glyph_map` is the text map of the page before outside text was inpainted, which
    still holds inside the bubbles.
    """
    if not bubble_data:
        return _as_mode(image, target_mode), []
    log_message("Cleaning speech bubbles...", verbose=config.verbose)
    cleaned_cv, processed_bubbles_info = _clean_speech_bubbles_for_page(
        image,
        bubble_data,
        config,
        config.device,
        processing_scale,
        config.verbose,
        pil_to_cv2(image),
        glyph_map,
    )
    return _as_mode(cv2_to_pil(cleaned_cv), target_mode), processed_bubbles_info


def _finish_deferred_cleaning(
    outside_work,
    image: Image.Image,
    bubble_data: list[dict[str, Any]],
    config: MangaTranslatorConfig,
    processing_scale: float,
    target_mode: str
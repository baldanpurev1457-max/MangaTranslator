import time
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import quote

import gradio as gr
import torch
from PIL import Image

from core.config import MangaTranslatorConfig
from core.pipeline import natural_path_sort_key
from core.terminology import load_terms
from core.text.text_processing import text_layout_control_interactivity
from core.validation import (
    validate_mutually_exclusive_modes,
    validate_zip_file,
)
from utils import cancellation
from utils.exceptions import CancellationError, ValidationError
from utils.model_metadata import (
    flux_sdcpp_diffusion_quants,
    flux_sdcpp_text_encoder_quants,
    flux_sdcpp_valid_text_encoder_quant,
    flux_sdnq_quants,
    is_anthropic_model_family,
    is_deepseek_vision_model,
    is_mimo_multimodal_model,
    is_openai_model_family,
    is_opencode_multimodal_model,
    is_zai_vision_model,
)
from utils.path_list import FAILED_DIRNAME, read_image_paths_from_txt

from . import logic, settings_manager, utils
from .ui_models import (
    UICleaningSettings,
    UIConfigState,
    UIDetectionSettings,
    UIGeneralSettings,
    UIOutputSettings,
    UIOutsideTextSettings,
    UIRenderingSettings,
    UITranslationLLMSettings,
    UITranslationProviderSettings,
    map_ui_to_backend_config,
)

ERROR_PREFIX = "❌ Error: "
SUCCESS_PREFIX = "✅ "


def _radio_choices(values):
    return [(value, value) for value in values]


def _clean_error_message(message: Any) -> str:
    """Normalize error text for display and avoid duplicate prefixes/quotes."""
    try:
        text = str(message).strip()
    except Exception:
        text = ""

    if (len(text) >= 2) and (
        (text[0] == text[-1] == "'") or (text[0] == text[-1] == '"')
    ):
        text = text[1:-1].strip()

    if text.startswith(ERROR_PREFIX):
        return text
    return f"{ERROR_PREFIX}{text}"


def _status_update(message: str) -> gr.update:
    """Create a gr.update() for the status textbox with calculated line count.

    Accounts for both explicit newlines and text wrapping (~120 chars per line).
    """
    line_count = 0
    for line in message.split("\n"):
        # Each segment takes at least 1 line, plus additional lines for wrapping
        line_count += max(1, (len(line) + 119) // 120)
    return gr.update(value=message, lines=line_count)


def _build_ui_state_from_args(args: tuple, is_batch: bool) -> UIConfigState:
    """Build UIConfigState from UI component arguments, handling single vs batch mode differences."""
    (
        confidence,
        conjoined_confidence,
        panel_confidence,
        seg_model_val,
        bubble_detector_model_val,
        conjoined_detection_checkbox_val,
        osb_text_verification_checkbox_val,
        use_panel_sorting_checkbox_val,
        thresholding_value,
        use_otsu_threshold,
        auto_threshold,
        inpaint_colored_bubbles,
        roi_shrink_px,
        provider_selector,
        google_api_key,
        openai_api_key,
        anthropic_api_key,
        xai_api_key,
        meta_api_key,
        deepseek_api_key,
        zai_api_key,
        moonshot_api_key,
        mimo_api_key,
        qwencloud_api_key,
        opencode_api_key,
        opencode_tier,
        openrouter_api_key,
        openai_compatible_url_input,
        openai_compatible_api_key_input,
        config_model_name,
        temperature,
        top_p,
        top_k,
        use_custom_sampling_val,
        max_tokens,
        config_reading_direction,
        config_translation_mode,
        ocr_method_val,
        ocr_correction_val,
        force_cache_translations_val,
        input_language,
        output_language,
        font_dropdown,
        max_font_size,
        min_font_size,
        auto_font_size,
        line_spacing_mult,
        use_ligatures,
        output_format,
        jpeg_quality,
        png_compression,
        verbose,
        cleaning_only_toggle,
        upscaling_only_val,
        test_mode_toggle,
        enable_web_search_val,
        enable_code_execution_val,
        image_detail_val,
        media_resolution_val,
        media_resolution_bubbles_val,
        media_resolution_context_val,
        reasoning_effort_val,
        effort_val,
        verbosity_val,
        send_full_page_context_val,
        whiteout_conjoined_bubbles_val,
        upscale_method_val,
        bubble_min_side_pixels_val,
        context_image_max_side_pixels_val,
        osb_min_side_pixels_val,
        hyphenate_before_scaling_val,
        detach_trailing_punctuation_val,
        auto_vertical_text_val,
        vertical_line_spacing_mult_val,
        vertical_font_size_mult_val,
        hyphenation_min_word_length_val,
        badness_exponent_val,
        padding_pixels_val,
        supersampling_factor_val,
        outside_text_enabled_val,
        outside_text_seed_val,
        outside_text_inpainting_method_val,
        outside_text_flux_backend_val,
        outside_text_flux_low_vram_val,
        outside_text_flux_sdnq_quant_val,
        outside_text_flux_sdcpp_cache_mode_val,
        outside_text_flux_sdcpp_diffusion_quant_val,
        outside_text_flux_sdcpp_text_encoder_quant_val,
        outside_text_flux_num_inference_steps_val,
        outside_text_flux_luminance_correction_val,
        outside_text_flux_upscale_small_crops_val,
        outside_text_flux_group_regions_val,
        outside_text_flux_preserve_art_val,
        outside_text_flux_residual_diff_threshold_val,
        outside_text_osb_confidence_val,
        outside_text_osb_text_free_only_val,
        text_segmentation_val,
        outside_text_osb_recover_missed_text_val,
        outside_text_min_area_ignore_ratio_percent_val,
        outside_text_enable_page_number_filtering_val,
        outside_text_page_filter_margin_threshold_val,
        outside_text_page_filter_min_area_ratio_val,
        outside_text_huggingface_token_val,
        outside_text_osb_font_pack_val,
        outside_text_osb_max_font_size_val,
        outside_text_osb_min_font_size_val,
        outside_text_osb_use_ligatures_val,
        outside_text_osb_outline_ratio_val,
        outside_text_osb_line_spacing_val,
        outside_text_osb_padding_pixels_val,
        outside_text_osb_auto_vertical_text_val,
        outside_text_osb_vertical_line_spacing_mult_val,
        outside_text_osb_vertical_font_size_mult_val,
        outside_text_bbox_expansion_percent_width_val,
        outside_text_bbox_expansion_percent_height_val,
        outside_text_osb_render_expansion_narrow_multiplier_val,
        outside_text_osb_render_expansion_aspect_ratio_threshold_val,
        outside_text_osb_render_expansion_tiny_multiplier_val,
        outside_text_osb_render_expansion_area_threshold_percent_val,
        outside_text_text_box_proximity_ratio_val,
        outside_text_osb_follow_tilt_val,
        outside_text_osb_max_tilt_deg_val,
        outside_text_osb_min_tilt_deg_val,
        outside_text_osb_tilt_confidence_threshold_val,
        image_upscale_mode_val,
        image_upscale_factor_val,
        image_upscale_model_val,
        auto_scale_val,
        split_long_strips_val,
        batch_input_language,
        batch_output_language,
        batch_font_dropdown,
        special_instructions_val,
        batch_special_instructions_val,
        ero_doujinshi_mode_val,
        batch_ero_doujinshi_mode_val,
        batch_parallel_requests_val,
        batch_parallel_within_pages_val,
        overlap_llm_with_inpaint_val,
        batch_overlap_llm_with_inpaint_val,
        batch_retry_failed_once_val,
        batch_previous_context_image_count_val,
        batch_previous_context_text_count_val,
        batch_terminology_memory_val,
        batch_glossary_file_val,
    ) = args

    final_input_language = batch_input_language if is_batch else input_language
    final_output_language = batch_output_language if is_batch else output_language
    final_font_pack = batch_font_dropdown if is_batch else font_dropdown
    final_special_instructions = (
        batch_special_instructions_val if is_batch else special_instructions_val
    )
    final_overlap_llm_with_inpaint = (
        batch_overlap_llm_with_inpaint_val if is_batch else overlap_llm_with_inpaint_val
    )
    final_ero_doujinshi_mode = (
        batch_ero_doujinshi_mode_val if is_batch else ero_doujinshi_mode_val
    )

    return UIConfigState(
        detection=UIDetectionSettings(
            confidence=confidence,
            conjoined_confidence=conjoined_confidence,
            panel_confidence=panel_confidence,
            seg_model=seg_model_val,
            bubble_detector_model=bubble_detector_model_val,
            conjoined_detection=conjoined_detection_checkbox_val,
            use_osb_text_verification=osb_text_verification_checkbox_val,
            use_panel_sorting=use_panel_sorting_checkbox_val,
        ),
        cleaning=UICleaningSettings(
            thresholding_value=thresholding_value,
            use_otsu_threshold=use_otsu_threshold,
            auto_threshold=auto_threshold,
            roi_shrink_px=int(roi_shrink_px),
            inpaint_colored_bubbles=inpaint_colored_bubbles,
            text_segmentation=bool(text_segmentation_val),
        ),
        outside_text=UIOutsideTextSettings(
            enabled=outside_text_enabled_val,
            seed=int(outside_text_seed_val),
            huggingface_token=outside_text_huggingface_token_val,
            inpainting_method=outside_text_inpainting_method_val,
            flux_backend=outside_text_flux_backend_val,
            flux_low_vram=outside_text_flux_low_vram_val,
            flux_sdnq_quant=outside_text_flux_sdnq_quant_val,
            flux_sdcpp_cache_mode=outside_text_flux_sdcpp_cache_mode_val,
            flux_sdcpp_diffusion_quant=outside_text_flux_sdcpp_diffusion_quant_val,
            flux_sdcpp_text_encoder_quant=outside_text_flux_sdcpp_text_encoder_quant_val,
            flux_num_inference_steps=int(outside_text_flux_num_inference_steps_val),
            flux_luminance_correction=outside_text_flux_luminance_correction_val,
            flux_upscale_small_crops=outside_text_flux_upscale_small_crops_val,
            flux_group_regions=outside_text_flux_group_regions_val,
            flux_preserve_art=outside_text_flux_preserve_art_val,
            flux_residual_diff_threshold=float(
                outside_text_flux_residual_diff_threshold_val
            ),
            osb_confidence=float(outside_text_osb_confidence_val),
            osb_text_free_only=bool(outside_text_osb_text_free_only_val),
            osb_recover_missed_text=bool(outside_text_osb_recover_missed_text_val),
            min_area_ignore_ratio=float(outside_text_min_area_ignore_ratio_percent_val)
            / 100.0,
            enable_page_number_filtering=outside_text_enable_page_number_filtering_val,
            page_filter_margin_threshold=float(
                outside_text_page_filter_margin_threshold_val
            ),
            page_filter_min_area_ratio=float(
                outside_text_page_filter_min_area_ratio_val
            ),
            osb_font_dir=outside_text_osb_font_pack_val,
            osb_max_font_size=int(outside_text_osb_max_font_size_val),
            osb_min_font_size=int(outside_text_osb_min_font_size_val),
            osb_use_ligatures=outside_text_osb_use_ligatures_val,
            osb_outline_ratio=float(outside_text_osb_outline_ratio_val),
            osb_line_spacing=float(outside_text_osb_line_spacing_val),
            osb_padding_pixels=float(outside_text_osb_padding_pixels_val),
            osb_auto_vertical_text=outside_text_osb_auto_vertical_text_val,
            osb_vertical_line_spacing_mult=float(
                outside_text_osb_vertical_line_spacing_mult_val
            ),
            osb_vertical_font_size_mult=float(
                outside_text_osb_vertical_font_size_mult_val
            ),
            bbox_expansion_percent_width=float(
                outside_text_bbox_expansion_percent_width_val
            ),
            bbox_expansion_percent_height=float(
                outside_text_bbox_expansion_percent_height_val
            ),
            osb_render_expansion_narrow_multiplier=float(
                outside_text_osb_render_expansion_narrow_multiplier_val
            ),
            osb_render_expansion_tiny_multiplier=float(
                outside_text_osb_render_expansion_tiny_multiplier_val
            ),
            osb_render_expansion_aspect_ratio_threshold=float(
                outside_text_osb_render_expansion_aspect_ratio_threshold_val
            ),
            osb_render_expansion_area_ratio_threshold=float(
                outside_text_osb_render_expansion_area_threshold_percent_val
            )
            / 100.0,
            text_box_proximity_ratio=float(outside_text_text_box_proximity_ratio_val),
            osb_follow_tilt=bool(outside_text_osb_follow_tilt_val),
            osb_max_tilt_deg=float(outside_text_osb_max_tilt_deg_val),
            osb_min_tilt_deg=float(outside_text_osb_min_tilt_deg_val),
            osb_tilt_confidence_threshold=float(
                outside_text_osb_tilt_confidence_threshold_val
            ),
        ),
        provider_settings=UITranslationProviderSettings(
            provider=provider_selector,
            google_api_key=google_api_key,
            openai_api_key=openai_api_key,
            anthropic_api_key=anthropic_api_key,
            xai_api_key=xai_api_key,
            meta_api_key=meta_api_key,
            deepseek_api_key=deepseek_api_key,
            zai_api_key=zai_api_key,
            moonshot_api_key=moonshot_api_key,
            mimo_api_key=mimo_api_key,
            qwencloud_api_key=qwencloud_api_key,
            opencode_api_key=opencode_api_key,
            opencode_tier=("go" if "go" in str(opencode_tier).lower() else "zen"),
            openrouter_api_key=openrouter_api_key,
            openai_compatible_url=openai_compatible_url_input,
            openai_compatible_api_key=openai_compatible_api_key_input,
        ),
        llm_settings=UITranslationLLMSettings(
            model_name=config_model_name,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            reading_direction=config_reading_direction,
            translation_mode=config_translation_mode,
            ocr_method=ocr_method_val,
            send_full_page_context=send_full_page_context_val,
            whiteout_conjoined_bubbles=whiteout_conjoined_bubbles_val,
            upscale_method=upscale_method_val,
            bubble_min_side_pixels=bubble_min_side_pixels_val,
            context_image_max_side_pixels=context_image_max_side_pixels_val,
            osb_min_side_pixels=osb_min_side_pixels_val,
            special_instructions=final_special_instructions,
            ero_doujinshi_mode=bool(final_ero_doujinshi_mode),
            ocr_correction=bool(ocr_correction_val),
            force_cache_translations=bool(force_cache_translations_val),
        ),
        rendering=UIRenderingSettings(
            max_font_size=max_font_size,
            min_font_size=min_font_size,
            auto_font_size=bool(auto_font_size),
            line_spacing_mult=line_spacing_mult,
            use_ligatures=use_ligatures,
            hyphenate_before_scaling=hyphenate_before_scaling_val,
            detach_trailing_punctuation=detach_trailing_punctuation_val,
            auto_vertical_text=auto_vertical_text_val,
            vertical_line_spacing_mult=float(vertical_line_spacing_mult_val),
            vertical_font_size_mult=float(vertical_font_size_mult_val),
            hyphenation_min_word_length=hyphenation_min_word_length_val,
            badness_exponent=badness_exponent_val,
            padding_pixels=padding_pixels_val,
            supersampling_factor=int(supersampling_factor_val),
        ),
        output=UIOutputSettings(
            output_format=output_format,
            jpeg_quality=jpeg_quality,
            png_compression=png_compression,
            image_upscale_mode=image_upscale_mode_val,
            image_upscale_factor=image_upscale_factor_val,
            image_upscale_model=image_upscale_model_val,
        ),
        general=UIGeneralSettings(
            verbose=verbose,
            cleaning_only=cleaning_only_toggle,
            upscaling_only=upscaling_only_val,
            test_mode=test_mode_toggle,
            enable_web_search=enable_web_search_val,
            enable_code_execution=enable_code_execution_val,
            use_custom_sampling=use_custom_sampling_val,
            image_detail=image_detail_val,
            media_resolution=media_resolution_val,
            media_resolution_bubbles=media_resolution_bubbles_val,
            media_resolution_context=media_resolution_context_val,
            reasoning_effort=reasoning_effort_val,
            effort=effort_val,
            verbosity=verbosity_val,
            auto_scale=auto_scale_val,
            split_long_strips=split_long_strips_val,
            overlap_llm_with_inpaint=bool(final_overlap_llm_with_inpaint),
        ),
        input_language=final_input_language,
        output_language=final_output_language,
        font_pack=final_font_pack,
        batch_input_language=batch_input_language,
        batch_output_language=batch_output_language,
        batch_font_pack=batch_font_dropdown,
        batch_ero_doujinshi_mode=bool(batch_ero_doujinshi_mode_val),
        batch_parallel_requests=int(batch_parallel_requests_val),
        batch_parallel_within_pages=bool(batch_parallel_within_pages_val),
        batch_retry_failed_once=bool(batch_retry_failed_once_val),
        batch_previous_context_image_count=int(batch_previous_context_image_count_val),
        batch_previous_context_text_count=int(batch_previous_context_text_count_val),
        batch_terminology_memory=bool(batch_terminology_memory_val),
        batch_glossary_file=str(batch_glossary_file_val or "").strip(),
    )


def _validate_ui_state(ui_state: UIConfigState) -> None:
    """Validate UI state including modes and API keys. Raises gr.Error on validation failure."""
    try:
        validate_mutually_exclusive_modes(
            ui_state.general.cleaning_only,
            ui_state.general.upscaling_only,
            ui_state.general.test_mode,
        )
    except ValidationError as e:
        raise gr.Error(f"{ERROR_PREFIX}{e!s}") from e

    if (
        not ui_state.general.cleaning_only
        and not ui_state.general.upscaling_only
        and not ui_state.general.test_mode
    ):
        api_key_to_validate = ""
        provider_selector = ui_state.provider_settings.provider
        if provider_selector == "Google":
            api_key_to_validate = ui_state.provider_settings.google_api_key
        elif provider_selector == "OpenAI":
            api_key_to_validate = ui_state.provider_settings.openai_api_key
        elif provider_selector == "Anthropic":
            api_key_to_validate = ui_state.provider_settings.anthropic_api_key
        elif provider_selector == "SpaceXAI":
            api_key_to_validate = ui_state.provider_settings.xai_api_key
        elif provider_selector == "Meta Model":
            api_key_to_validate = ui_state.provider_settings.meta_api_key
        elif provider_selector == "DeepSeek":
            api_key_to_validate = ui_state.provider_settings.deepseek_api_key
        elif provider_selector == "Z.ai":
            api_key_to_validate = ui_state.provider_settings.zai_api_key
        elif provider_selector == "Moonshot AI":
            api_key_to_validate = ui_state.provider_settings.moonshot_api_key
        elif provider_selector == "Xiaomi MiMo":
            api_key_to_validate = ui_state.provider_settings.mimo_api_key
        elif provider_selector == "QwenCloud":
            api_key_to_validate = ui_state.provider_settings.qwencloud_api_key
        elif provider_selector == "OpenCode":
            api_key_to_validate = ui_state.provider_settings.opencode_api_key
        elif provider_selector == "OpenRouter":
            api_key_to_validate = ui_state.provider_settings.openrouter_api_key
        elif provider_selector == "OpenAI-Compatible":
            api_key_to_validate = ui_state.provider_settings.openai_compatible_api_key

        api_valid, api_msg = utils.validate_api_key(
            api_key_to_validate, provider_selector
        )
        if not api_valid and not (
            provider_selector == "OpenAI-Compatible" and not api_key_to_validate
        ):
            raise gr.Error(f"{ERROR_PREFIX}{api_msg}")

    if (
        ui_state.provider_settings.provider == "OpenAI-Compatible"
        and not ui_state.general.cleaning_only
        and not ui_state.general.upscaling_only
        and not ui_state.general.test_mode
    ):
        if not ui_state.provider_settings.openai_compatible_url:
            raise gr.Error(f"{ERROR_PREFIX}OpenAI-Compatible URL is required.")
        if not ui_state.provider_settings.openai_compatible_url.startswith(
            ("http://", "https://")
        ):
            raise gr.Error(
                f"{ERROR_PREFIX}Invalid OpenAI-Compatible URL format. Must start with http:// or https://",
            )

    if ui_state.outside_text.enabled:
        hf_valid, hf_msg = utils.validate_huggingface_token(
            ui_state.outside_text.huggingface_token
        )
        if not hf_valid:
            raise gr.Error(f"{ERROR_PREFIX}{hf_msg}")


def _format_single_success_message(
    result_image: Image.Image,
    backend_config: MangaTranslatorConfig,
    font_dir_path: Path,
    save_path: Path,
    processing_time: float,
) -> str:
    """Formats the success message for single image translation."""
    width, height = result_image.size
    provider = backend_config.translation.provider
    model_name = backend_config.translation.model_name
    thinking_status_str = utils.format_thinking_status(
        provider,
        model_name,
        backend_config.translation.reasoning_effort,
    )
    temp_val = backend_config.translation.temperature
    top_p_val = backend_config.translation.top_p
    top_k_val = backend_config.translation.top_k

    llm_params_str = f"• LLM Params: Temp={temp_val:.2f}, Top-P={top_p_val:.2f}"
    param_notes = ""
    if provider == "Google":
        llm_params_str += f", Top-K={top_k_val}"
    elif provider == "Anthropic":
        llm_params_str += f", Top-K={top_k_val}"
        param_notes = " (Temp clamped <= 1.0)"
    elif provider == "OpenAI":
        param_notes = " (Top-K N/A)"
    elif provider == "OpenRouter":
        if is_openai_model_family(model_name) or is_anthropic_model_family(model_name):
            param_notes = " (Temp clamped <= 1.0, Top-K N/A)"
        else:
            llm_params_str += f", Top-K={top_k_val}"
    elif provider == "OpenAI-Compatible":
        llm_params_str += f", Top-K={top_k_val}"
    llm_params_str += param_notes

    if backend_config.cleaning_only:
        processing_mode_str = "Cleaning Only"
    elif backend_config.upscaling_only:
        processing_mode_str = "Upscaling Only"
    else:
        processing_mode_str = "Translation"

    if backend_config.test_mode:
        model_display = "<Test Mode>"
    elif backend_config.cleaning_only:
        model_display = "<Cleaning-only Mode>"
    elif backend_config.upscaling_only:
        model_display = "<Upscaling-only Mode>"
    else:
        model_display = f"{model_name}{thinking_status_str}"

    msg_parts = [
        f"{SUCCESS_PREFIX}{processing_mode_str} completed!\n",
        f"• Image Size: {width}x{height} pixels\n",
    ]

    if (
        getattr(backend_config, "preprocessing", None)
        and backend_config.preprocessing.enabled
    ):
        msg_parts.append(
            f"• Initial Image Upscaling: {backend_config.preprocessing.factor}x\n"
        )

    msg_parts.append(
        f"• Outside Text Detection: {'Enabled' if backend_config.outside_text.enabled else 'Disabled'}\n"
    )

    if backend_config.outside_text.enabled:
        msg_parts.append(
            f"• Inpainting Method: {backend_config.outside_text.inpainting_method}\n"
        )
        if backend_config.outside_text.osb_font_dir:
            osb_font_pack_name = Path(backend_config.outside_text.osb_font_dir).name
            msg_parts.append(f"• OSB Font Pack: {osb_font_pack_name}\n")

    msg_parts.extend(
        [
            f"• Provider: {provider}\n",
            f"• Model: {model_display}\n",
            f"• Source Language: {backend_config.translation.input_language}\n",
            f"• Target Language: {backend_config.translation.output_language}\n",
            f"• Reading Direction: {backend_config.translation.reading_direction.upper()}\n",
            f"• Translation Mode: {backend_config.translation.translation_mode}\n",
        ]
    )

    if (
        not backend_config.cleaning_only
        and not backend_config.upscaling_only
        and backend_config.translation.translation_mode == "two-step"
    ):
        msg_parts.append(
            f"• OCR Correction: {'On' if backend_config.translation.ocr_correction else 'Off'}\n"
        )

    if not backend_config.cleaning_only and not backend_config.upscaling_only:
        msg_parts.append(
            f"• Force Cache Translations: {'On' if backend_config.translation.force_cache_translations else 'Off'}\n"
        )
        msg_parts.append(
            f"• Full-Page Context: {'On' if backend_config.translation.send_full_page_context else 'Off'}\n"
        )
        previous_context_count = backend_config.translation.previous_context_image_count
        if previous_context_count:
            msg_parts.append(f"• Previous Context Images: {previous_context_count}\n")

    msg_parts.append(
        f"• Upscale Method: {backend_config.translation.upscale_method.title()}\n"
    )

    if not backend_config.cleaning_only and not backend_config.upscaling_only:
        msg_parts.append(f"{llm_params_str}\n")

    msg_parts.append(f"• Font Pack: {font_dir_path.name}\n")

    if backend_config.output.upscale_final_image:
        msg_parts.append(
            f"• Final Image Upscaling: {backend_config.output.image_upscale_factor}x\n"
        )

    if backend_config.output.output_format == "png":
        msg_parts.append("• Output Format: png\n")
        msg_parts.append(
            f"• PNG Compression: {backend_config.output.png_compression}\n"
        )
    elif backend_config.output.output_format == "jpeg":
        msg_parts.append("• Output Format: jpeg\n")
        msg_parts.append(f"• JPEG Quality: {backend_config.output.jpeg_quality}\n")
    else:
        try:
            ext = save_path.suffix.lower()
        except Exception:
            ext = ""
        if ext in {".jpg", ".jpeg"}:
            msg_parts.append("• Output Format: auto → jpeg\n")
            msg_parts.append(f"• JPEG Quality: {backend_config.output.jpeg_quality}\n")
        elif ext == ".png":
            msg_parts.append("• Output Format: auto → png\n")
            msg_parts.append(
                f"• PNG Compression: {backend_config.output.png_compression}\n"
            )
        elif ext == ".webp":
            msg_parts.append("• Output Format: auto → webp\n")
        else:
            msg_parts.append("• Output Format: auto\n")

    msg_parts.extend(
        [
            f"\n• Processing Time: {processing_time:.2f} seconds\n",
            f"• Saved to: {save_path}",
        ]
    )
    return "".join(msg_parts)


def _format_batch_success_message(
    results: dict[str, Any],
    backend_config: MangaTranslatorConfig,
    font_dir_path: Path,
) -> str:
    """Formats the success message for batch processing."""
    success_count = results["success_count"]
    error_count = results["error_count"]
    total_images = success_count + error_count
    processing_time = results["processing_time"]
    output_path = results["output_path"]
    seconds_per_image = processing_time / success_count if success_count > 0 else 0

    provider = backend_config.translation.provider
    model_name = backend_config.translation.model_name
    thinking_status_str = utils.format_thinking_status(
        provider,
        model_name,
        backend_config.translation.reasoning_effort,
    )
    temp_val = backend_config.translation.temperature
    top_p_val = backend_config.translation.top_p
    top_k_val = backend_config.translation.top_k

    llm_params_str = f"• LLM Params: Temp={temp_val:.2f}, Top-P={top_p_val:.2f}"
    param_notes = ""
    if provider == "Google":
        llm_params_str += f", Top-K={top_k_val}"
    elif provider == "Anthropic":
        llm_params_str += f", Top-K={top_k_val}"
        param_notes = " (Temp clamped <= 1.0)"
    elif provider == "OpenAI":
        param_notes = " (Top-K N/A)"
    elif provider == "OpenRouter":
        if is_openai_model_family(model_name) or is_anthropic_model_family(model_name):
            param_notes = " (Temp clamped <= 1.0, Top-K N/A)"
        else:
            llm_params_str += f", Top-K={top_k_val}"
    elif provider == "OpenAI-Compatible":
        param_notes = " (Top-K N/A)"
    llm_params_str += param_notes

    failure_details = ""
    if error_count > 0:
        failed_pages = results.get("errors", {})
        failure_parts = [f"• Warning: {error_count} image(s) failed to process.\n"]
        if failed_pages:
            failure_parts.append("\nFailed pages:\n")
            failure_parts.extend(
                f"• {filename}: {error_msg}\n"
                for filename, error_msg in failed_pages.items()
            )
        failure_details = "".join(failure_parts)

    if backend_config.cleaning_only:
        processing_mode_str = "Cleaning Only"
    elif backend_config.upscaling_only:
        processing_mode_str = "Upscaling Only"
    else:
        processing_mode_str = "Translation"

    if backend_config.test_mode:
        model_display = "<Test Mode>"
    elif backend_config.cleaning_only:
        model_display = "<Cleaning-only Mode>"
    elif backend_config.upscaling_only:
        model_display = "<Upscaling-only Mode>"
    else:
        model_display = f"{model_name}{thinking_status_str}"

    msg_parts = [
        f"{SUCCESS_PREFIX}Batch {processing_mode_str.lower()} completed!\n",
    ]

    if (
        getattr(backend_config, "preprocessing", None)
        and backend_config.preprocessing.enabled
    ):
        msg_parts.append(
            f"• Initial Image Upscaling: {backend_config.preprocessing.factor}x\n"
        )

    msg_parts.append(
        f"• Outside Text Detection: {'Enabled' if backend_config.outside_text.enabled else 'Disabled'}\n"
    )

    if backend_config.outside_text.enabled:
        msg_parts.append(
            f"• Inpainting Method: {backend_config.outside_text.inpainting_method}\n"
        )
        if backend_config.outside_text.osb_font_dir:
            osb_font_pack_name = Path(backend_config.outside_text.osb_font_dir).name
            msg_parts.append(f"• OSB Font Pack: {osb_font_pack_name}\n")

    msg_parts.extend(
        [
            f"• Provider: {provider}\n",
            f"• Model: {model_display}\n",
            f"• Source Language: {backend_config.translation.input_language}\n",
            f"• Target Language: {backend_config.translation.output_language}\n",
            f"• Reading Direction: {backend_config.translation.reading_direction.upper()}\n",
            f"• Translation Mode: {backend_config.translation.translation_mode}\n",
        ]
    )

    if (
        not backend_config.cleaning_only
        and not backend_config.upscaling_only
        and backend_config.translation.translation_mode == "two-step"
    ):
        msg_parts.append(
            f"• OCR Correction: {'On' if backend_config.translation.ocr_correction else 'Off'}\n"
        )

    if not backend_config.cleaning_only and not backend_config.upscaling_only:
        msg_parts.append(
            f"• Force Cache Translations: {'On' if backend_config.translation.force_cache_translations else 'Off'}\n"
        )
        msg_parts.append(
            f"• Full-Page Context: {'On' if backend_config.translation.send_full_page_context else 'Off'}\n"
        )
        previous_context_count = backend_config.translation.previous_context_image_count
        if previous_context_count:
            msg_parts.append(f"• Previous Context Images: {previous_context_count}\n")

    msg_parts.append(
        f"• Upscale Method: {backend_config.translation.upscale_method.title()}\n"
    )

    if not backend_config.cleaning_only and not backend_config.upscaling_only:
        msg_parts.ap
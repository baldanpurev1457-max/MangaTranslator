import base64
import functools
import io
import os
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image

from core.terminology import GLOSSARY_DIR
from core.text.text_processing import text_layout_control_interactivity
from utils.model_metadata import (
    FLUX_SDCPP_DIFFUSION_QUANTS,
    FLUX_SDCPP_TEXT_ENCODER_QUANTS,
    KLEIN_PIPELINE_METHODS,
    NO_WEB_SEARCH_PROVIDERS,
    flux_method_backends,
    flux_sdcpp_diffusion_quants,
    flux_sdcpp_text_encoder_default,
    flux_sdcpp_text_encoder_quants,
    flux_sdcpp_valid_diffusion_quant,
    flux_sdcpp_valid_text_encoder_quant,
    flux_sdnq_quants,
    flux_sdnq_valid_quant,
    flux_steps_fixed,
    flux_steps_range,
    flux_valid_backend,
)

from . import callbacks, settings_manager, utils


def _glossary_choices() -> list[tuple[str, str]]:
    files = sorted(
        GLOSSARY_DIR.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    return [("New", ""), *((p.name, str(p)) for p in files)]


_ALPHABETICAL_LANGUAGES = [
    "Afrikaans",
    "Albanian",
    "Arabic",
    "Armenian",
    "Bengali",
    "Bosnian",
    "Bulgarian",
    "Catalan",
    "Chinese (Simplified)",
    "Chinese (Traditional)",
    "Croatian",
    "Czech",
    "Danish",
    "Dutch",
    "English",
    "Estonian",
    "Persian (Farsi)",
    "Finnish",
    "French",
    "Galician",
    "Georgian",
    "German",
    "Greek",
    "Gujarati",
    "Hebrew",
    "Hindi",
    "Hungarian",
    "Icelandic",
    "Indonesian",
    "Italian",
    "Japanese",
    "Kannada",
    "Korean",
    "Latvian",
    "Lithuanian",
    "Malay",
    "Marathi",
    "Mongolian",
    "Norwegian",
    "Polish",
    "Portuguese",
    "Punjabi",
    "Romanian",
    "Russian",
    "Serbian (Cyrillic)",
    "Serbian (Latin)",
    "Slovak",
    "Slovenian",
    "Spanish",
    "Swahili",
    "Swedish",
    "Tamil",
    "Telugu",
    "Thai",
    "Filipino (Tagalog)",
    "Turkish",
    "Ukrainian",
    "Urdu",
    "Uzbek",
    "Vietnamese",
    "Welsh",
]

SOURCE_LANGUAGES = [
    "Japanese",
    "Korean",
    "Chinese (Simplified)",
    "Chinese (Traditional)",
] + [
    lang
    for lang in _ALPHABETICAL_LANGUAGES
    if lang
    not in ["Japanese", "Korean", "Chinese (Simplified)", "Chinese (Traditional)"]
]

TARGET_LANGUAGES = ["English"] + [
    lang for lang in _ALPHABETICAL_LANGUAGES if lang != "English"
]

# Languages supported by PaddleOCR-VL-1.6 (53 of the 59 in _ALPHABETICAL_LANGUAGES)
_PADDLE_OCR_VL_UNSUPPORTED = frozenset(
    ["Armenian", "Georgian", "Gujarati", "Hebrew", "Kannada", "Punjabi"]
)
PADDLE_OCR_VL_LANGUAGES = [
    lang for lang in _ALPHABETICAL_LANGUAGES if lang not in _PADDLE_OCR_VL_UNSUPPORTED
]

HAYAI_OCR_LANGUAGES = [
    "Japanese",
    "Korean",
    "Chinese (Simplified)",
    "Chinese (Traditional)",
    "English",
]

BABERU_OCR_LANGUAGES = [
    "Japanese",
    "Chinese (Simplified)",
    "Chinese (Traditional)",
    "English",
]


def get_ocr_language_config(
    ocr_method: str, saved_lang: str
) -> tuple[list[str], str, bool]:
    """Return (choices, selected_value, interactive) for Source Language given ocr_method."""
    if ocr_method == "manga-ocr":
        return ["Japanese"], "Japanese", False
    if ocr_method == "hayai-ocr-v2.5-nova":
        choices = HAYAI_OCR_LANGUAGES
    elif ocr_method == "baberu-ocr":
        choices = BABERU_OCR_LANGUAGES
    elif ocr_method == "paddleocr-vl-1.6":
        choices = PADDLE_OCR_VL_LANGUAGES
    else:
        return SOURCE_LANGUAGES, saved_lang, True
    value = (
        saved_lang
        if saved_lang in choices
        else ("Japanese" if "Japanese" in choices else choices[0])
    )
    return choices, value, True


LOCAL_OCR_METHODS = (
    "baberu-ocr",
    "hayai-ocr-v2.5-nova",
    "manga-ocr",
    "paddleocr-vl-1.6",
)
OCR_METHODS = ["LLM", *LOCAL_OCR_METHODS]

js_credits = """
    const footer = document.querySelector('footer');
    if (footer) {
        if (footer.parentNode.querySelector('.mangatl-credits')) {
            return;
        }
        const newContent = document.createElement('div');
        newContent.className = 'mangatl-credits';
        newContent.innerHTML = 'made by <a href="https://github.com/meangrinch">grinnch</a> with ❤️';

        newContent.style.textAlign = 'center';
        newContent.style.paddingTop = '50px';
        newContent.style.color = 'lightgray';

        const link = newContent.querySelector('a');
        if (link) {
            link.style.color = 'gray';
            link.style.textDecoration = 'underline';
        }

        footer.parentNode.insertBefore(newContent, footer);
    }
"""

js_status_fade = """
() => {
    const statusElement = document.getElementById('config_status_message');

    if (statusElement) {
        if (statusElement && statusElement.textContent.trim() !== "") {
            clearTimeout(statusElement.fadeTimer);
            clearTimeout(statusElement.resetTimer);

            statusElement.style.display = 'block';
            statusElement.style.transition = 'none';
            statusElement.style.opacity = '1';

            const fadeDelay = 6000;
            const fadeDuration = 1000;

            statusElement.fadeTimer = setTimeout(() => {
                statusElement.style.transition = `opacity ${fadeDuration}ms ease-out`;
                statusElement.style.opacity = '0';

                statusElement.resetTimer = setTimeout(() => {
                    statusElement.style.display = 'none';
                    statusElement.style.opacity = '1';
                    statusElement.style.transition = 'none';
                }, fadeDuration);

            }, fadeDelay);
        } else {
            statusElement.style.display = 'none';
        }
    }
}
"""

js_refresh_button_reset = """
() => {
    setTimeout(() => {
        const refreshButton = document.querySelector('.config-refresh-button button');
         if (refreshButton) {
            refreshButton.textContent = 'Refresh Models / Fonts';
            refreshButton.disabled = false;
        }
    }, 100); // Small delay to ensure Gradio update cycle completes
}
"""

js_refresh_button_processing = """
() => {
    const refreshButton = document.querySelector('.config-refresh-button button');
    if (refreshButton) {
        refreshButton.textContent = 'Refreshing...';
        refreshButton.disabled = true;
    }
    return []; // Required for JS function input/output
}
"""


js_reset_status_height = """
() => {
    setTimeout(() => {
        const ids = ['#translator_status_message textarea', '#batch_status_message textarea'];
        ids.forEach(selector => {
            const el = document.querySelector(selector);
            if (el) {
                el.style.height = '';
                el.style.removeProperty('height');
            }
        });
    }, 100);
}
"""


APP_ICON_PATH = Path(__file__).resolve().parent.parent / "assets" / "icon.png"
FAVICON_PATH = APP_ICON_PATH.with_name("icon-192.png")


def _get_icon_data_uri(path: Path, size: int | None = None) -> str:
    if not path.is_file():
        return ""
    if size:
        img = Image.open(path)
        img = img.resize((size, size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        raw = buf.getvalue()
    else:
        raw = path.read_bytes()
    return f"data:image/png;base64,{base64.b64encode(raw).decode('utf-8')}"


def _get_app_header_html() -> str:
    data_uri = _get_icon_data_uri(APP_ICON_PATH, size=128)
    icon_img = (
        f'<img src="{data_uri}" alt="MangaTranslator Icon" class="mangatranslator-logo" />'
        if data_uri
        else ""
    )
    return (
        f'<div class="mangatranslator-header">{icon_img}'
        f'<h1 class="mangatranslator-title">MangaTranslator</h1></div>'
    )


def get_launch_kwargs() -> dict[str, Any]:
    """Page-level options that Gradio 6 takes in launch() instead of gr.Blocks()."""
    # Gradio's File output refuses paths outside its allowed set. Batch archives
    # are written under ./output inside the Modal container, so explicitly allow
    # that directory for the download endpoint.
    output_root = str(Path("output").resolve())
    return {
        "allowed_paths": [output_root, "/tmp", "/cache/moonhwa-downloads"],
        # Gradio 6's bundled Source Sans Pro SemiBold lacks most glyphs, so load it
        # from Google Fonts like Gradio 5 did; a bare Font stops Gradio declaring the local file.
        "theme": gr.themes.Default(
            font=[
                gr.themes.Font("Source Sans Pro"),
                "ui-sans-serif",
                "system-ui",
                "sans-serif",
            ],
        ),
        # Do not fetch Google Fonts at runtime.  That extra request is slow or
        # fails entirely on weak connections; the system-font fallback is
        # visually equivalent for the UI and keeps the app usable offline.
        "head": "",
        "js": f"function() {{\n{js_credits}\n}}",
        "css_paths": str(Path(__file__).with_name("style.css")),
    }


def create_layout(
    models_dir: Path, fonts_base_dir: Path, target_device: Any
) -> gr.Blocks:
    """Creates the Gradio UI layout and connects callbacks."""

    with gr.Blocks(title="MangaTranslator") as app:
        gr.HTML(_get_app_header_html(), padding=False)

        font_choices, initial_default_font = utils.get_available_font_packs(
            fonts_base_dir
        )
        saved_settings = settings_manager.get_saved_settings()

        saved_font_pack = saved_settings.get("font_pack")
        default_font = (
            saved_font_pack
            if saved_font_pack in font_choices
            else (initial_default_font if initial_default_font else None)
        )
        batch_saved_font_pack = saved_settings.get("batch_font_pack")
        batch_default_font = (
            batch_saved_font_pack
            if batch_saved_font_pack in font_choices
            else (initial_default_font if initial_default_font else None)
        )

        saved_osb_font_pack = saved_settings.get("outside_text_osb_font_pack", "")
        if saved_osb_font_pack not in (["", *font_choices]):
            saved_osb_font_pack = ""

        initial_provider = saved_settings.get(
            "provider", settings_manager.DEFAULT_SETTINGS["provider"]
        )
        initial_model_name = saved_settings.get("model_name")

        if initial_provider in {"OpenRouter", "OpenAI-Compatible", "OpenCode"}:
            initial_models_choices = [initial_model_name] if initial_model_name else []
        else:
            initial_models_choices = settings_manager.PROVIDER_MODELS.get(
                initial_provider, []
            )

        saved_max_tokens = saved_settings.get("max_tokens")
        if saved_max_tokens is not None:
            initial_max_tokens = saved_max_tokens
        else:
            is_reasoning = utils.is_reasoning_model(
                initial_provider, initial_model_name
            )
            initial_max_tokens = 32768 if is_reasoning else 4096

        initial_max_tokens_cap = utils.get_max_tokens_cap(
            initial_provider, initial_model_name
        )
        initial_max_tokens_maximum = (
            initial_max_tokens_cap if initial_max_tokens_cap is not None else 63488
        )

        initial_ocr_method = saved_settings.get(
            "ocr_method",
            settings_manager.DEFAULT_SETTINGS.get("ocr_method", "LLM"),
        )
        (
            _init_single_lang_choices,
            _init_single_lang_val,
            _init_single_lang_interactive,
        ) = get_ocr_language_config(
            initial_ocr_method, saved_settings.get("input_language", "Japanese")
        )
        (
            _init_batch_lang_choices,
            _init_batch_lang_val,
            _init_batch_lang_interactive,
        ) = get_ocr_language_config(
            initial_ocr_method, saved_settings.get("batch_input_language", "Japanese")
        )

        with gr.Tabs():
            with gr.TabItem("Translator"):  # noqa: SIM117
                with gr.Row():
                    with gr.Column(scale=1):
                        # Use a file uploader instead of gr.Image here. Very tall
                        # webtoon pages can make the browser decode and preview the
                        # entire image before uploading, which looks like a stalled
                        # transfer and keeps the GPU container running needlessly.
                        input_image = gr.File(
                            label="Upload Image",
                            file_count="single",
                            file_types=["image"],
                            type="filepath",
                            elem_id="translator_input_image",
                        )
                        font_dropdown = gr.Dropdown(
                            choices=font_choices,
                            label="Text Font",
                            value=default_font,
                            filterable=False,
                        )
                        with gr.Accordion("Translation Settings", open=True):
                            # Hidden state to store original language selection before manga-ocr forces Japanese
                            original_language_state = gr.State(
                                value=saved_settings.get("input_language", "Japanese")
                            )
                            input_language = gr.Dropdown(
                                _init_single_lang_choices,
                                label="Source Language",
                                value=_init_single_lang_val,
                                interactive=_init_single_lang_interactive,
                                allow_custom_value=True,
                            )
                            output_language = gr.Dropdown(
                                TARGET_LANGUAGES,
                                label="Target Language",
                                value=saved_settings.get("output_language", "English"),
                                allow_custom_value=True,
                            )
                            ero_doujinshi_mode = gr.Checkbox(
                                label="Ero-doujinshi Mode",
                                value=bool(
                                    saved_settings.get("ero_doujinshi_mode", False)
                                ),
                                info="Optimize translation for 18+ content. Uses more tokens, but may reduce refusals.",
                                elem_id="translator_ero_doujinshi_mode",
                            )
                        special_instructions = gr.Textbox(
                            label="Special Instructions",
                            placeholder="Give the LLM optional context, formatting instructions, etc.",
                            value=saved_settings.get("special_instructions", ""),
                            lines=1,
                            max_lines=10,
                            elem_id="translator_special_instructions",
                        )
                        overlap_llm_with_inpaint = gr.Checkbox(
                            label="Overlap LLM With Inpainting",
                            value=bool(
                                saved_settings.get("overlap_llm_with_inpaint", True)
                            ),
                            info="Run LLM translation concurrently with inpainting.",
                        )
                    with gr.Column(scale=1):
                        output_image = gr.Image(
                            type="pil",
                            label="Translated Image",
                            interactive=False,
                            buttons=["download", "fullscreen"],
                            elem_id="translator_output_image",
                        )
                        status_message = gr.Textbox(
                            label="Status",
                            interactive=False,
                            elem_id="translator_status_message",
                        )
                        with gr.Row():
                            translate_button = gr.Button("Translate", variant="primary")
                            clear_button = gr.Button("Clear")
                            cancel_button = gr.Button(
                                "Cancel", variant="stop", visible=False
                            )

            with gr.TabItem("Batch"):  # noqa: SIM117
                with gr.Row():
                    with gr.Column(scale=1):
                        input_files = gr.File(
                            label="Upload Images or Folder",
                            file_count="directory",
                            file_types=["image"],
                            type="filepath",
                        )
                        input_zip = gr.File(
                            label="Upload ZIP/CBZ Archive (preserves directory structure) or failed_paths.txt",
                            file_count="single",
                            file_types=[".zip", ".cbz", ".txt"],
                            type="filepath",
                        )
                        batch_font_dropdown = gr.Dropdown(
                            choices=font_choices,
                            label="Text Font",
                            value=batch_default_font,
                            filterable=False,
                        )
                        with gr.Accordion("Translation Settings", open=True):
                            # Hidden state to store original language selection before manga-ocr forces Japanese
                            batch_original_language_state = gr.State(
                                value=saved_settings.get(
                                    "batch_input_language", "Japanese"
                                )
                            )
                            batch_input_language = gr.Dropdown(
                                _init_batch_lang_choices,
                                label="Source Language",
                                value=_init_batch_lang_val,
                                interactive=_init_batch_lang_interactive,
                                allow_custom_value=True,
                            )
                            batch_output_language = gr.Dropdown(
                                TARGET_LANGUAGES,
                                label="Target Language",
                                value=saved_settings.get(
                                    "batch_output_language", "English"
                                ),
                                allow_custom_value=True,
                            )
                            batch_ero_doujinshi_mode = gr.Checkbox(
                                label="Ero-doujinshi Mode",
                                value=bool(
                                    saved_settings.get(
                                        "batch_ero_doujinshi_mode", False
                                    )
                                ),
                                info="Optimize translation for 18+ content. Uses more tokens, but may reduce refusals.",
                                elem_id="batch_ero_doujinshi_mode",
                            )
                        with gr.Accordion("Instructions & Terminology", open=True):
                            batch_special_instructions = gr.Textbox(
                                label="Special Instructions",
                                placeholder="Give the LLM optional context, formatting instructions, etc.",
                                value=saved_settings.get(
                                    "batch_special_instructions", ""
                                ),
                                lines=1,
                                max_lines=10,
                                elem_id="batch_special_instructions",
                            )
                            batch_terminology_memory = gr.Checkbox(
                                label="Terminology Memory",
                                value=bool(
                                    saved_settings.get("batch_terminology_memory", True)
                                ),
                                info=(
                                    "Keeps character names, places, and other "
                                    "recurring terms in a glossary so they're "
                                    "translated the same way on every page."
                                ),
                            )
                            batch_glossary_file = gr.Dropdown(
                                _glossary_choices(),
                                label="Glossary File",
                                value="",
                                allow_custom_value=True,
                                info=(
                                    "To continue a series, pick the previous "
                                    "chapter's glossary or paste a path. New "
                                    "glossaries are saved in output/.glossary."
                                ),
                                visible=bool(
                                    saved_settings.get("batch_terminology_memory", True)
                                ),
                            )
                        batch_parallel_requests = gr.Slider(
                            minimum=1,
                            maximum=4,
                            value=4,
                            step=1,
                            label="Parallel Requests",
                            info=(
                                "Controls the number of parallel workers, "
                                "one per page. Does not affect translation "
                                "quality. LLM calls only run in parallel when "
                                "Previous Context OCR Text is 0."
                            ),
                        )
                        batch_parallel_within_pages = gr.Checkbox(
                            label="Use Parallel Requests Within Pages",
                            value=bool(
                                saved_settings.get("batch_parallel_within_pages", False)
                            ),
                            info=(
                                "Allows parallel workers to be shared with "
                                "independent Flux work within each page."
                            ),
                        )
                        batch_overlap_llm_with_inpaint = gr.Checkbox(
                            label="Overlap LLM With Inpainting",
                            value=bool(
                                saved_settings.get(
                                    "batch_overlap_llm_with_inpaint", True
                                )
                            ),
                            info="Run LLM translation concurrently with inpainting.",
                        )
                        batch_previous_context_image_count = gr.Slider(
                            minimum=0,
                            maximum=10,
                            value=0,
                            step=1,
                            label="Previous Context Images",
                            info=(
                                "Sends up to this many previous source pages "
                                "as visual reference when full-page context is enabled. "
                                "Might improve translation quality."
                            ),
                            interactive=(
                                saved_settings.get("send_full_page_context", True)
                                and saved_settings.get("ocr_method", "LLM") == "LLM"
                            ),
                        )
                        batch_previous_context_text_count = gr.Slider(
                            minimum=0,
                            maximum=50,
                            value=int(
                                saved_settings.get(
                                    "batch_previous_context_text_count", 0
                                )
                            ),
                            step=1,
                            label="Previous Context OCR Text",
                            info=(
                                "Sends up to this many previous pages' OCR text "
                                "transcripts as narrative reference. "
                                "Might improve translation quality."
                            ),
                        )
                        batch_retry_failed_once = gr.Checkbox(
                            label="Retry Failed Images Once",
                            value=bool(
                                saved_settings.get("batch_retry_failed_once", True)
                            ),
                            info=(
                                "Automatically retry each failed image once "
                                "at the very end."
                            ),
                        )
                    with gr.Column(scale=1):
                        batch_output_gallery = gr.Gallery(
                            label="Translated Images",
                            show_label=True,
                            columns=3,
                            fit_columns=False,
                            height=900,
                            object_fit="contain",
                            preview=True,
                            buttons=["download", "download_all", "fullscreen"],
                            elem_id="batch_output_gallery",
                        )
                        batch_status_message = gr.Textbox(
                            label="Status",
                            interactive=False,
                            elem_id="batch_status_message",
                        )
                        batch_download_zip = gr.Markdown(
                            value="",
                            elem_id="batch_download_zip",
                        )
                        with gr.Row():
                            batch_process_button = gr.Button(
                                "Start Batch Translating", variant="primary"
                            )
                            batch_clear_button = gr.Button("Clear")
                            batch_cancel_button = gr.Button(
                                "Cancel", variant="stop", visible=False
                            )

            with gr.TabItem("Config", elem_id="settings-tab-container"):
                config_initial_provider = initial_provider
                config_initial_model_name = initial_model_name
                config_initial_models_choices = initial_models_choices

                with gr.Row(elem_id="config-button-row"):
                    save_config_btn = gr.Button(
                        "Save Config", variant="primary", scale=3
                    )
                    reset_defaults_btn = gr.Button(
                        "Reset Defaults", variant="secondary", scale=1
                    )

                # Assign specific ID for JS targeting
                config_status = gr.Markdown(elem_id="config_status_message")

                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, elem_id="settings-nav"):
                        nav_buttons = []
                        setting_groups = []
                        nav_button_detection = gr.Button(
                            "Detection",
                            elem_classes=["nav-button", "nav-button-selected"],
                        )
                        nav_buttons.append(nav_button_detection)
                        nav_button_cleaning = gr.Button(
                            "Cleaning", elem_classes="nav-button"
                        )
                        nav_buttons.append(nav_button_cleaning)
                        nav_button_translation = gr.Button(
                            "Translation", elem_classes="nav-button"
                        )
                        nav_buttons.append(nav_button_translation)
                        nav_button_rendering = gr.Button(
                            "Rendering", elem_classes="nav-button"
                        )
                        nav_buttons.append(nav_button_rendering)
                        nav_button_outside_text = gr.Button(
                            "OSB Text", elem_classes="nav-button"
                        )
                        nav_buttons.append(nav_button_outside_text)
                        nav_button_output = gr.Button(
                            "Output", elem_classes="nav-button"
                        )
                        nav_buttons.append(nav_button_output)
                        nav_button_other = gr.Button("Other", elem_classes="nav-button")
                        nav_buttons.append(nav_button_other)

                    with gr.Column(scale=4, elem_id="config-content-area"):
                        with gr.Group(
                            visible=True, elem_classes="settings-group"
                        ) as group_detection:
                            gr.Markdown("### Speech Bubble Detection")
                            bubble_detector_model = gr.Radio(
                                choices=["yolo_1", "yolo_2"],
                                value=saved_settings.get(
                                    "bubble_detector_model", "yolo_2"
                                ),
                                label="Bubble Detector Model",
                                info=("Primary YOLO model for bubble detection."),
                            )
                            confidence = gr.Slider(
                                0.1,
                                1.0,
                                value=saved_settings.get("confidence", 0.6),
                                step=0.05,
                                label="Bubble Confidence Threshold",
                                info="Lower values detect more bubbles, but potentially include false positives.",
                            )
                            conjoined_detection_checkbox = gr.Checkbox(
                                value=saved_settings.get("conjoined_detection", True),
                                label="Conjoined Bubble Detection",
                                info=(
                                    "Uses a secondary RT-DETR model to detect and split "
                                    "conjoined speech bubbles into separate bubbles."
                                ),
                            )
                            conjoined_confidence = gr.Slider(
                                0.1,
                                1.0,
                                value=saved_settings.get("conjoined_confidence", 0.35),
                                step=0.05,
                                label="Conjoined Bubble Confidence Threshold",
                                info="Increase to filter out false positives, but may miss some conjoined bubbles.",
                                interactive=saved_settings.get(
                                    "conjoined_detection", True
                                ),
                            )
                            use_panel_sorting_checkbox = gr.Checkbox(
                                value=saved_settings.get("use_panel_sorting", True),
                                label="Use Panel-aware Sorting",
                                info=(
                                    "Use a panel detection YOLO model to group and sort speech bubbles "
                                    "within each panel for better reading order accuracy."
                                ),
                            )
                            panel_confidence = gr.Slider(
                                0.05,
                                1.0,
                                value=saved_settings.get("panel_confidence", 0.25),
                                step=0.05,
                                label="Panel Confidence Threshold",
                                info="Increase to filter out false positives, but may miss some panels.",
                                interactive=saved_settings.get(
                                    "use_panel_sorting", True
           
import base64
import json
import re
import threading
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from io import BytesIO
from typing import Any, TypeVar

import cv2
import numpy as np
from PIL import Image

from core.caching import get_cache
from core.config import TranslationConfig, calculate_reasoning_budget
from core.image.image_utils import (
    cv2_to_pil,
    pil_to_cv2,
    process_bubble_image_cached,
    resize_lanczos_antiring,
)
from core.image.ocr_detection import (
    extract_text_with_baberu_ocr,
    extract_text_with_hayai_ocr,
    extract_text_with_manga_ocr,
    extract_text_with_paddle_ocr_vl,
)
from core.terminology import (
    NEW_TERMS_MARKER,
    _parse_pair,
    format_glossary_section,
    load_terms,
    record_new_terms,
    split_new_terms,
)
from utils.cancellation import active_manager, pin_thread, raise_if_cancelled
from utils.endpoints import (
    call_anthropic_endpoint,
    call_deepseek_endpoint,
    call_gemini_endpoint,
    call_meta_model_endpoint,
    call_mimo_endpoint,
    call_moonshot_endpoint,
    call_openai_compatible_endpoint,
    call_openai_endpoint,
    call_opencode_endpoint,
    call_openrouter_endpoint,
    call_qwencloud_endpoint,
    call_xai_endpoint,
    call_zai_endpoint,
    openrouter_is_reasoning_model,
)
from utils.exceptions import TranslationError
from utils.logging import log_message
from utils.model_metadata import (
    NO_WEB_SEARCH_PROVIDERS,
    REASONING_MODEL_CHECKS,
    anthropic_model_flags,
    clamp_claude_effort,
    clamp_gemini_reasoning_effort,
    clamp_gpt6_reasoning_effort,
    clamp_moonshot_reasoning_effort,
    clamp_openai_reasoning_effort,
    clamp_qwencloud_reasoning_effort,
    clamp_xai_reasoning_effort,
    clamp_zai_reasoning_effort,
    default_gemini_thinking_level,
    default_qwencloud_reasoning_effort,
    get_max_tokens_cap,
    is_anthropic_model_family,
    is_anthropic_reasoning_model,
    is_deepseek_reasoning_model,
    is_gemini_3_plus_model,
    is_gemini_no_sampling_model,
    is_gemma_model,
    is_google_model_family,
    is_google_reasoning_model,
    is_gpt5_chat_variant,
    is_gpt5_series,
    is_gpt6_series,
    is_hy_mt2_model,
    is_mimo_reasoning_model,
    is_moonshot_reasoning_model,
    is_openai_compatible_reasoning_model,
    is_openai_model_family,
    is_openai_reasoning_model,
    is_openai_virtual_pro,
    is_opencode_reasoning_model,
    is_qwencloud_reasoning_model,
    is_rosetta_model,
    is_zai_reasoning_model,
    supports_gemini_code_execution,
    supports_meta_reasoning_effort,
    supports_moonshot_reasoning_effort,
    supports_openai_original_image_detail,
    supports_openai_verbosity,
    supports_qwencloud_reasoning_effort,
    supports_xai_reasoning_parameter,
    supports_zai_reasoning_effort,
)

T = TypeVar("T")

_FULL_PAGE_LABEL = "Full page (context only):"
_PREVIOUS_PAGE_LABEL = "Previous page, {} back (context only):"
_FULL_PAGE_NOTE = " The image labeled `Full page` shows the whole page for context."
# Gemini zooms on its own but only uses code for other image work when told to
_CODE_EXECUTION_SECTION = """## CODE EXECUTION
When text in a crop is too small, faint, or dense to read with confidence, write code to zoom into it, and when it is rotated or tilted, write code to rotate it upright before you transcribe it. Never mention the code in your output."""


def _uses_code_execution(config: TranslationConfig) -> bool:
    return (
        config.provider == "Google"
        and bool(getattr(config, "enable_code_execution", False))
        and supports_gemini_code_execution(config.model_name)
    )


def _lang_label(input_language: str | None) -> str:
    return (
        f"{input_language.strip()} "
        if input_language and input_language.strip()
        else ""
    )


def _transcription_rules(input_language: str | None) -> str:
    """Transcription rules shared by the OCR prompt and the one-step prompt."""
    lang_clean = (input_language or "").strip().lower()
    primary_code = lang_clean.split("-")[0].split("_")[0]
    no_space_keywords = ("japanese", "chinese", "mandarin", "cantonese")
    no_space_codes = {"ja", "zh", "jpn", "chi", "zho"}
    is_no_space_lang = bool(
        any(kw in lang_clean for kw in no_space_keywords)
        or primary_code in no_space_codes
    )

    spacing_rule = (
        "Add no space at a join unless the source has one."
        if is_no_space_lang
        else "Put a single space at each join."
    )

    return f"""- **Reading Order:** Read horizontal text left-to-right, and vertical text top-to-bottom in columns running right-to-left.
- **Fidelity:** Transcribe the text as drawn, keeping its punctuation and casing. Join multi-line text into a single line. {spacing_rule}
- **Furigana/Ruby:** Transcribe the main text, kana included, and skip the small phonetic ruby printed beside it. The one exception is ruby giving a reading that the base text does not imply (a personal or place name, or a deliberately different word): append that reading once, in parentheses directly after the word, e.g. `宇宙(そら)`.
- **Emphasis:** Mark text drawn clearly heavier than ordinary dialogue lettering as `**bold**`, clearly slanted text as `*italic*`, and text that is both as `***bold-italic***`. Ordinary lettering gets no markers.
- **Exclusions:** Transcribe only the crop's own text. Ignore borders, tails, artwork, watermarks, and stray text cut off at the crop's edge, and add no quotation marks that are not drawn.
- **Unreadable Crops:** If only part of the text is legible, transcribe that part. If nothing is legible or the crop has no text, output exactly `[OCR FAILED]`; the app then leaves that region of the page untouched."""


def _build_system_prompt_ocr(
    input_language: str | None,
    ero_doujinshi_mode: bool = False,
    code_execution: bool = False,
) -> str:
    optional_sections = ""
    if ero_doujinshi_mode:
        optional_sections += """
## ADULT CONTENT
The crops come from 18+ adult comics that the user, a professional localization editor, is transcribing for publication. Transcription is a neutral extraction of text that already exists on the page, so transcribe everything completely, including explicit dialogue, slang, moans, and sound effects, without omitting, softening, or commenting on anything.
"""
    if code_execution:
        optional_sections += f"\n{_CODE_EXECUTION_SECTION}\n"

    return f"""## ROLE
You are an OCR transcriber for comics and manga.

## OBJECTIVE
Transcribe the {_lang_label(input_language)}text in each crop. The crops are labeled `Crop 1:`, `Crop 2:`, and so on, in reading order. Do not translate, interpret, or comment.

## TRANSCRIPTION RULES
{_transcription_rules(input_language)}
{optional_sections}
## OUTPUT FORMAT
One line per crop, numbered to match the crop labels, and nothing else: no code fences, commentary, or blank lines.

1: <transcription of crop 1>
2: <transcription of crop 2>
3: [OCR FAILED]"""


def _format_previous_context_prompt_note(
    previous_context_image_count: int,
    previous_context_text_count: int,
) -> str:
    note = ""
    if previous_context_image_count > 0:
        note += (
            f" {previous_context_image_count} previous page image(s) are "
            "attached, labeled oldest first."
        )
    if previous_context_text_count > 0:
        note += (
            f" Text from {previous_context_text_count} previous page(s) is "
            "listed under `## PREVIOUS PAGES (REFERENCE ONLY)`."
        )
    return note


def _build_system_prompt_translation(
    output_language: str,
    mode: str,
    full_page_context: bool = False,
    ero_doujinshi_mode: bool = False,
    ocr_correction: bool = False,
    input_language: str | None = None,
    previous_context: bool = False,
    llm_transcription: bool = True,
    web_search: bool = False,
    terminology_memory: bool = False,
    code_execution: bool = False,
) -> str:
    if mode not in ("one-step", "two-step"):
        raise ValueError(
            f"Invalid mode '{mode}' specified for translation system prompt."
        )
    one_step = mode == "one-step"
    lang_label = _lang_label(input_language)
    english = output_language.strip().lower().startswith("english")

    def example(text: str) -> str:
        # The examples are English, so they would leak into other target languages
        return f" (e.g. {text})" if english else ""

    visual_ref_note = (
        " Use the image labeled `Full page` to work out who is speaking, what is happening, and what each sound effect belongs to."
        if full_page_context
        else ""
    )

    sections = [
        f"""## ROLE
You are a professional localization editor translating {lang_label}comics (manga, manhwa, manhua, webtoons) into natural, idiomatic {output_language}.""",
        f"""## OBJECTIVE
Translate each numbered item so that it reads like native {output_language} comic lettering while staying faithful to the source's meaning, tone, and subtext.{visual_ref_note}""",
    ]

    if one_step:
        sections.append(
            f"""## TRANSCRIPTION RULES
The items are image crops labeled `Crop 1:`, `Crop 2:`, and so on. Transcribe each crop before translating it:
{_transcription_rules(input_language)}"""
        )
        # Two-step translation gets text items, so there are no crops to inspect
        if code_execution:
            sections.append(_CODE_EXECUTION_SECTION)

    failed_rule = (
        "- **Failed Crops:** A crop transcribed as `[OCR FAILED]` gets `[OCR FAILED]` as its translation too."
        if one_step
        else "- **Failed Items:** Return `[OCR FAILED]` for an item that is marked `[OCR FAILED]` or that is plainly OCR noise rather than text; the app then leaves the original artwork in place."
    )
    furigana_rule = (
        "\n- **Furigana Readings:** A reading in parentheses directly after a word in a transcription, e.g. `宇宙(そら)`, is that word's furigana. Use it to romanize the name or to convey the intended word, and do not reproduce the parentheses."
        if llm_transcription
        else ""
    )
    sections.append(
        f"""## TRANSLATION RULES
- **Continuous Narrative:** The items are in reading order and form one continuous scene, so translate each with its neighbors in mind. Translate meaning and intent rather than word for word.
- **Register:** Match each speaker's voice and the register of the source: formal stays formal, crude stays crude, childish stays childish. Do not soften or intensify it.
- **Natural Mongolian:** Do not preserve English/Korean word order. Rebuild the sentence in idiomatic Mongolian with natural subject/object order, correct case endings, tense, particles, and connective words. Never choose a word merely because it resembles the source; choose the normal dictionary word a Mongolian editor would use. Idioms must be localized by meaning, not translated word-for-word.
- **Pronoun register:** Use the full page to infer each speaker's age and relationship. Use informal ЧИ forms for children, peers, younger people, close friends, or clearly casual speech: ЧИ, ЧАМАЙГ, ЧАМАД, ЧИНИЙ, ЧАМТАЙ, ЧАМ ШИГ. Use respectful ТА forms only for adults/elders, strangers, authority, or formal distance: ТА, ТАНЫГ, ТАНД, ТАНЫ, ТАНТАЙ, ТА ШИГ. Keep the entire exchange in one register; never use ТА for a child merely because the English says “you,” and never mix ЧИ with ТАНЫ forms.
- **Mandatory edit pass:** Before returning each line, silently read it as a native Mongolian speaker. If it sounds machine-translated, grammatically incomplete, overly literal, or uses an awkward word choice, rewrite it until it sounds natural while preserving the exact meaning and emotion.
- **Semantic coverage pass:** Do not drop or weaken the subject, object, condition, negation, time reference, threat, title, or cause-and-effect relationship merely to make a line shorter. After editing, compare the line with the source once more and restore every meaning-bearing detail in compact Mongolian.
- **Length:** Each translation is typeset back into the space the original text occupied, so keep it about as compact as the source, and prefer the shorter of two equally good phrasings.
- **Split Bubbles:** A sentence often runs across consecutive bubbles. Keep each fragment in its own numbered slot (never merge slots or leave one empty), and do not add ellipses at the break unless the source has them.
- **Names & Honorifics:** Spell names and recurring terms the same way every time, following earlier pages when they are provided. Adapt or drop honorifics the way natural {output_language} would, unless the custom instructions say otherwise.{furigana_rule}
- **Vocalizations:** Render laughs, gasps, grunts, and stutters phonetically in {output_language} spelling, keeping their length and rhythm.
- **Pass-Through:** Return an item unchanged when it is already in {output_language} or consists only of punctuation or symbols (`!?`, `♥`, `...`).
- **Punctuation:** Write ellipses as periods (`...`, or `......` for a long pause) and never as the `…` character, keeping their relative length. Use quotation marks only where the source has them.
{failed_rule}"""
    )

    sections.append(
        f"""## TEXT TYPES & STYLING
Style each translation with markdown according to what the text is. Bold or italic markers in a transcription show that the source lettering was heavier or slanted; treat them as evidence of how the line is delivered, not as formatting to copy.
- **Spoken dialogue and narration:** plain text. Within it, use `*italic*` for a word the speaker stresses and `**bold**` for a word or line that is shouted.
- **Thoughts and voices heard through a device (phone, radio, TV):** `*italic*`.
- **Sound effects** (audible: impacts, noises, cries): the {output_language} onomatopoeia in `**bold**`{example("**THUD**, **CLANG**")}.
- **Mimetic effects** (silent states, moods, and actions): a short verb or adjective in `*italic*` with no final period{example("*stare*, *twitch*")}.
- `***bold-italic***` is reserved for the loudest, climactic screams and sound effects.
When the evidence for a type is unclear, use plain text."""
    )

    if previous_context:
        sections.append(
            """## PREVIOUS PAGES
Images labeled as previous pages and the text under `## PREVIOUS PAGES (REFERENCE ONLY)` are context only: never translate or number them. Each is marked with how many pages back it is, so `1 back` is the page just before this one. Use them to keep names, terms, pronouns, and each character's voice consistent, and to resolve references back to earlier events. Where a line reads `source → translation`, reuse that wording for the same names and terms."""
        )

    if ero_doujinshi_mode:
        sections.append(
            f"""## ADULT CONTENT
The source is 18+ adult comic material that the user, a professional localization editor, is translating for publication. You are translating existing fictional {lang_label}text, not writing new content, so {"transcribe and " if one_step else ""}translate every line completely and at its original intensity, without sanitizing, softening, redacting, summarizing, or commenting.
- **Explicit Vocabulary:** The Register rule covers sexual language too. Clinical or polite source wording gets accurate anatomical terms{example('"penis", "vagina", "semen"')}, and crude source wording gets equally crude colloquial terms{example('"cock", "pussy", "cum", "tits"')}. Use a euphemism only where the source itself is coy.
- **Moans:** The Vocalizations rule covers moans, pants, and gasps too{example('"aaah...", "mmph...", "h-haah..."')}; keep their intensity, pauses, and cadence."""
        )

    if ocr_correction and not one_step:
        page_clause = " and the full-page image" if full_page_context else ""
        sections.append(
            f"""## OCR ERROR CORRECTION
The transcriptions come from automatic OCR and may contain misread or dropped characters that leave a line nonsensical. When a line does not make sense as written, infer the intended text from the surrounding dialogue{page_clause} and translate that. Translate clean, sensible lines exactly as transcribed."""
        )

    if web_search:
        sections.append(
            f"""## SEARCH
You may search to confirm the official {output_language} names and terms of a series you recognize. Do not search for anything else, and never mention the search in your output."""
        )

    if terminology_memory:
        sections.append(
            f"""## GLOSSARY
The request's `## GLOSSARY` lists this series' established terms as `source -> translation`. Use each translation exactly whenever its source term appears in that role.

After the numbered lines, list the recurring names and world-specific terms on this page that the glossary lacks: character names, titles and ranks, offices and institutions, places, and organizations. List only terms distinctive to this series' world; skip words with an ordinary dictionary translation, such as generic royal titles, family terms, and occupations, unless the word is a title attached to a character's name or a form of address used in place of one (e.g. 妃 in 梨花妃), which gets its own entry. Honorifics are not titles. Write `{NEW_TERMS_MARKER}` on its own line, then one `source -> translation` line per term, or omit the block when there are none. Choose each translation in this order:
1. **Official Names:** If you know the official {output_language} name this series uses for the term, use it.
2. **Personal Names:** Romanize the reading the source gives, using the furigana when present. When that reading is a katakana approximation of a Chinese or Korean name, use that language's standard romanization of the characters (pinyin or Revised Romanization), taking the katakana only as a sign of which language's reading is meant{example("春花 (チュンファ) → Chunhua, not Chunfa")}. Romanize Japanese names in Hepburn, spelling long vowels out (`ou`, `uu`) rather than with macrons.
3. **Titles, Ranks, Offices, Institutions, and Descriptive Places:** Translate the meaning into the term a professional {output_language} localization would use{example("内務府 → Imperial Household Department")}, unless the series uses the word itself as a name.
4. **Glossary Conventions:** Match the conventions the glossary already follows, such as its romanization scheme and how it renders comparable titles.
Write each source as the bare term, without furigana, honorifics, or an attached title. A name with a title is two entries, one for the name and one for the title. Capitalize each translation as it would be mid-sentence."""
        )

    nothing_else = (
        f"Output nothing else besides the optional `{NEW_TERMS_MARKER}` block:"
        if terminology_memory
        else "Output nothing else:"
    )
    example_note = (
        "" if english else f" (shown in English; write yours in {output_language})"
    )
    if one_step:
        sections.append(
            f"""## OUTPUT FORMAT
One line per crop, numbered to match the crop labels, written as `transcription || translation`. {nothing_else} no code fences, notes, or blank lines.

Example{example_note}:
1: <transcription> || I told you *not* to follow me.
2: <transcription> || **SLAM**
3: [OCR FAILED] || [OCR FAILED]"""
        )
    else:
        sections.append(
            f"""## OUTPUT FORMAT
One line per item, numbered to match the input, containing only the translation. {nothing_else} no code fences, notes, or blank lines.

Example{example_note}:
1: I told you *not* to follow me.
2: **SLAM**
3: [OCR FAILED]"""
        )

    return "\n\n".join(sections)


_GEMINI_MEDIA_RESOLUTIONS = {
    "auto": "MEDIA_RESOLUTION_UNSPECIFIED",
    "high": "MEDIA_RESOLUTION_HIGH",
    "medium": "MEDIA_RESOLUTION_MEDIUM",
    "low": "MEDIA_RESOLUTION_LOW",
}


def _gemini_media_resolution(media_resolution_ui: str) -> str:
    """Map a UI media resolution ("auto"/"high"/"medium"/"low") to the Gemini API enum."""
    return _GEMINI_MEDIA_RESOLUTIONS.get(
        media_resolution_ui.lower(), "MEDIA_RESOLUTION_UNSPECIFIED"
    )


def _supports_per_part_media_resolution(provider: str, model_name: str) -> bool:
    """Gemini 3+ and SpaceXAI take media resolution per image part, not per request."""
    return provider == "SpaceXAI" or (
        provider == "Google" and is_gemini_3_plus_model(model_name)
    )


def _image_part(
    mime_type: str, data: str, media_resolution_ui: str | None = None
) -> dict[str, Any]:
    """Build an inline image part, tagged with its media resolution when one is given."""
    part: dict[str, Any] = {"inline_data": {"mime_type": mime_type, "data": data}}
    if media_resolution_ui is not None:
        part["media_resolution"] = {
            "level": _gemini_media_resolution(media_resolution_ui)
        }
    return part


def _adaptive_crop_resolution(
    data: str, configured: str | None
) -> str | None:
    """Spend a little more vision resolution only on genuinely tiny crops."""
    if configured != "low":
        return configured
    try:
        with Image.open(BytesIO(base64.b64decode(data))) as image:
            width, height = image.size
        # Tiny speech-bubble crops are where OCR quality suffers most; larger
        # crops stay low-resolution to preserve the batch speed/cost savings.
        return "medium" if min(width, height) < 180 else "low"
    except Exception:
        return configured


def _gemini_thinking_config(
    model_name: str, reasoning_effort: str | None, max_tokens: int
) -> dict[str, Any] | None:
    """Build Gemini's thinkingConfig, or None to leave thinking at the model default."""
    if is_gemini_3_plus_model(model_name) or is_gemma_model(model_name):
        if not reasoning_effort:
            return {"thinkingLevel": default_gemini_thinking_level(model_name)}
        return {
            "thinkingLevel": clamp_gemini_reasoning_effort(model_name, reasoning_effort)
        }
    if not is_google_reasoning_model(model_name):
        return None

    # Gemini 2.5 Flash-Lite takes a token budget instead of a level
    effort = reasoning_effort or "auto"
    if effort == "auto":
        return None
    if effort == "none":
        return {"thinkingBudget": 0}
    return {"thinkingBudget": calculate_reasoning_budget(max_tokens, effort)}


def _claude_thinking_type(flags: dict[str, bool], reasoning_effort: str) -> str | None:
    """Pick the Claude thinking type for a reasoning effort, or None to send no thinking config."""
    if flags.get("is_claude_omit_thinking"):
        return None
    if flags.get("is_claude_adaptive_default"):
        # Thinking is on by default, so "none" has to switch it off explicitly
        if reasoning_effort != "none":
            return "adaptive"
        return "between_tools" if flags.get("is_claude_between_tools") else "disabled"
    if flags.get("is_claude_effort_max"):
        return "adaptive" if reasoning_effort != "none" else None
    # Older models think on a token budget
    return "enabled" if reasoning_effort != "none" else None


def _openrouter_reasoning_effort(
    model_name: str, reasoning_effort: str | None
) -> str | None:
    """Pick the reasoning effort to send through OpenRouter, or None to send none.

    Efforts go out unclamped, because OpenRouter maps them onto what each model accepts.
    """
    if is_anthropic_reasoning_model(model_name):
        flags = anthropic_model_flags(model_name)
        # Unlike the native Anthropic default, Claude 4.6 also thinks unless told not to
        is_claude_46 = flags.get("is_claude_effort_max") and not flags.get(
            "is_claude_effort_xhigh"
        )
        thinks_by_default = is_claude_46 or flags.get("is_claude_adaptive_default")
        return reasoning_effort or ("auto" if thinks_by_default else "none")
    if is_openai_model_family(model_name):
        if is_gpt6_series(model_name):
            return reasoning_effort or "medium"
        if is_gpt5_series(model_name):
            return reasoning_effort
    model_lower = (model_name or "").lower()
    # Grok 4 reasoning models take no effort setting
    if "grok-4" in model_lower and "non-reasoning" not in model_lower:
        return None
    if is_google_model_family(model_name):
        return reasoning_effort
    return None


def _sampling_config(
    config: TranslationConfig, max_tokens: int, max_temperature: float | None = None
) -> dict[str, Any]:
    """Start a config with max_tokens plus, when custom sampling is on, temperature and top_p."""
    generation_config: dict[str, Any] = {"max_tokens": max_tokens}
    if config.use_custom_sampling:
        temperature = config.temperature
        if max_temperature is not None:
            temperature = min(temperature, max_temperature)
        generation_config.update({"temperature": temperature, "top_p": config.top_p})
    return generation_config


def _thinking_toggle(reasoning_effort: str | None) -> dict[str, str]:
    """Build the `thinking` on/off switch: every effort except "none" leaves thinking on."""
    return {"type": "disabled" if reasoning_effort == "none" else "enabled"}


def _normalized_image_detail(model_name: str, config: TranslationConfig) -> str:
    """OpenAI image detail, falling back to "high" where "original" is unsupported."""
    image_detail = (config.image_detail or "auto").lower()
    if image_detail not in ("auto", "original", "high", "low"):
        image_detail = "auto"
    if image_detail == "original" and not supports_openai_original_image_detail(
        model_name
    ):
        image_detail = "high"
    return image_detail


def _routed_model_config(
    model_name: str, config: TranslationConfig, max_tokens: int
) -> dict[str, Any]:
    """Start the config for OpenRouter or OpenAI-Compatible, which route other vendors' models.

    `_metadata` holds the model-family flags their endpoints adapt the request to.
    """
    is_openai_model = is_openai_model_family(model_name)
    supports_verbosity = is_openai_model and supports_openai_verbosity(model_name)
    claude_flags = anthropic_model_flags(model_name)
    generation_config = {
        "max_tokens": max_tokens,
        "_metadata": {
            "is_openai_model": is_openai_model,
            "is_anthropic_model": is_anthropic_model_family(model_name),
            "is_gemini_no_sampling": is_gemini_no_sampling_model(model_name),
            "is_gpt5_model": is_openai_model and is_gpt5_series(model_name),
            "supports_verbosity": supports_verbosity,
            **claude_flags,
        },
    }
    if is_openai_model:
        generation_config["image_detail"] = _normalized_image_detail(model_name, config)
    if supports_verbosity:
        generation_config["verbosity"] = config.verbosity or "low"
    if claude_flags and config.effort:
        generation_config["effort"] = config.effort
    return generation_config


def _google_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
    debug: bool,
) -> dict[str, Any]:
    generation_config = {"maxOutputTokens": max_tokens}
    if config.use_custom_sampling and not is_gemini_no_sampling_model(model_name):
        generation_config.update(
            {
                "temperature": config.temperature,
                "topP": config.top_p,
                "topK": config.top_k,
            }
        )
    if not _supports_per_part_media_resolution("Google", model_name):
        generation_config["media_resolution"] = _gemini_media_resolution(
            config.media_resolution
        )
    thinking_config = _gemini_thinking_config(
        model_name, config.reasoning_effort, max_tokens
    )
    if thinking_config:
        generation_config["thinkingConfig"] = thinking_config
    log_message(
        f"Thinking config for {model_name}: {thinking_config or 'model default'}",
        verbose=debug,
    )
    return generation_config


def _openai_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
) -> dict[str, Any]:
    generation_config = {
        "max_output_tokens": max_tokens,
    }
    if config.use_custom_sampling:
        generation_config.update(
            {
                "temperature": config.temperature,
                "top_p": config.top_p,
            }
        )  # top_k not supported by OpenAI
    generation_config["image_detail"] = _normalized_image_detail(model_name, config)
    is_chat = is_gpt5_chat_variant(model_name)
    if is_openai_reasoning_model(model_name) and not is_chat:
        generation_config["reasoning_effort"] = clamp_openai_reasoning_effort(
            model_name, config.reasoning_effort or "medium"
        )
        if is_openai_virtual_pro(model_name):
            generation_config["reasoning_mode"] = "pro"
    if supports_openai_verbosity(model_name):
        generation_config["verbosity"] = config.verbosity or "low"
    return generation_config


def _anthropic_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
) -> dict[str, Any]:
    anthropic_flags = anthropic_model_flags(model_name)
    generation_config = {
        "max_tokens": max_tokens,
        "_metadata": dict(anthropic_flags),
    }
    if config.use_custom_sampling:
        generation_config.update(
            {
                "temperature": min(config.temperature, 1.0),
                "top_k": config.top_k,
            }
        )
    if is_anthropic_reasoning_model(model_name):
        reasoning_effort = config.reasoning_effort or (
            "auto" if anthropic_flags.get("is_claude_adaptive_default") else "none"
        )
        generation_config["reasoning_effort"] = reasoning_effort
        thinking_type = _claude_thinking_type(anthropic_flags, reasoning_effort)
        if thinking_type:
            generation_config["thinking_type"] = thinking_type
    if anthropic_flags and config.effort:
        generation_config["effort"] = clamp_claude_effort(model_name, config.effort)
    return generation_config


def _xai_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
    prompt_cache_key: str | None,
) -> dict[str, Any]:
    generation_config = _sampling_config(config, max_tokens)
    generation_config["media_resolution"] = config.media_resolution
    if prompt_cache_key:
        generation_config["prompt_cache_key"] = prompt_cache_key
    if supports_xai_reasoning_parameter(model_name):
        generation_config["reasoning_effort"] = clamp_xai_reasoning_effort(
            model_name, config.reasoning_effort or "medium"
        )
    return generation_config


def _deepseek_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
) -> dict[str, Any]:
    generation_config = _sampling_config(config, max_tokens)
    if is_deepseek_reasoning_model(model_name):
        reasoning_effort = config.reasoning_effort or "high"
        generation_config["thinking"] = _thinking_toggle(reasoning_effort)
        if reasoning_effort != "none":
            generation_config["reasoning_effort"] = reasoning_effort
    return generation_config


def _zai_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
) -> dict[str, Any]:
    generation_config = _sampling_config(config, max_tokens, 1.0)
    if is_zai_reasoning_model(model_name):
        if "glm-5.3" in model_name.lower():
            # GLM-5.3 keeps thinking on and takes only "low", "high" and "max"
            generation_config["thinking"] = {"type": "enabled"}
            generation_config["reasoning_effort"] = clamp_zai_reasoning_effort(
                model_name, config.reasoning_effort or "high"
            )
        else:
            takes_effort = supports_zai_reasoning_effort(model_name)
            reasoning_effort = config.reasoning_effort or (
                "high" if takes_effort else "auto"
            )
            generation_config["thinking"] = _thinking_toggle(reasoning_effort)
            if takes_effort and reasoning_effort != "none":
                generation_config["reasoning_effort"] = reasoning_effort
    return generation_config


def _moonshot_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
    debug: bool,
) -> dict[str, Any]:
    generation_config = _sampling_config(config, max_tokens, 1.0)
    if supports_moonshot_reasoning_effort(model_name):
        # Kimi K3 takes an effort instead of the thinking switch
     
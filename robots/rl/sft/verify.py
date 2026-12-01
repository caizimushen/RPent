# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen3.5 Jinja and ms-swift template verification for exported SFT samples."""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from robots.rl.sft.export import (
    _image_tokens_from_file,
    _is_validation_retry_message,
)


def render_ms_swift_row_with_qwen3_5_template(
    sample: dict[str, Any],
    *,
    ms_swift_repo: Path | None = None,
) -> tuple[str, list[tuple[str, float]]]:
    """Render an ``ms_swift`` row via ``ms-swift``'s actual ``Qwen3_5Template`` logic."""
    if ms_swift_repo is not None and str(ms_swift_repo) not in sys.path:
        sys.path.insert(0, str(ms_swift_repo))

    from swift.agent_template import agent_template_map
    from swift.loss_scale import get_loss_scale
    from swift.template.base import Template
    from swift.template.template_inputs import StdTemplateInputs
    from swift.template.templates.qwen import Qwen3_5Template, QwenTemplateMeta

    inputs = StdTemplateInputs.from_dict(sample)
    agent = agent_template_map["qwen3_5"]()
    meta = QwenTemplateMeta(
        "qwen3_5",
        template_cls=Qwen3_5Template,
        default_system=None,
        thinking_prefix="<think>\n",
        non_thinking_prefix="<think>\n\n</think>\n\n",
        default_enable_thinking=True,
        agent_template="qwen3_5",
        is_thinking=True,
    )
    agent.template_meta = meta

    class _LightweightQwen3_5(Qwen3_5Template):
        def __init__(self) -> None:
            self.template_meta = meta
            self.template_backend = "swift"
            self.use_chat_template = True
            self.mode = "train"
            self.task_type = "causal_lm"
            self.add_non_thinking_prefix = True
            self.preserve_thinking = True
            self.enable_thinking = True
            self.response_prefix = None
            self.chat_template_kwargs = {}
            self._agent_template = "qwen3_5"
            self._agent_template_cache = {"qwen3_5": agent}
            self._loss_scale = "default"
            self._loss_scale_cache = {"default": get_loss_scale("default")}
            self.is_binary_loss_scale = True

    tmpl = _LightweightQwen3_5()
    tmpl._preprocess_tools(inputs)
    tmpl._swift_prepare_inputs(inputs)
    res_ctx, loss_scales, _ = Template._swift_encode(tmpl, inputs)

    rendered_parts: list[str] = []
    segments: list[tuple[str, float]] = []
    for ctx, scale in zip(res_ctx, loss_scales, strict=True):
        text = str(ctx).replace(
            "<image>", "<|vision_start|><|image_pad|><|vision_end|>"
        )
        rendered_parts.append(text)
        segments.append((text, float(scale)))
    return "".join(rendered_parts), segments


def _strip_thinking_before_last_query(text: str) -> str:
    """Normalize ms-swift text for comparison when a Validation feedback turn exists.

    Qwen3.5-4B's static HF Jinja drops ``<think>...</think>`` prior to the last
    non-``<tool_response>`` user turn (i.e. ``Validation feedback:``), whereas
    RLinf's append-only rollout and ms-swift SFT (``preserve_thinking=True``)
    preserve all historical ``<think>`` blocks. Stripping those specific
    pre-feedback ``<think>`` blocks during verification still asserts 100%
    byte-for-byte equality on every tool call, tag, image marker, and turn after
    the feedback instead of skipping verification.
    """
    marker = "<|im_start|>user\nValidation feedback:\n"
    idx = text.rfind(marker)
    if idx < 0:
        return text
    prefix = text[:idx]
    suffix = text[idx:]
    cleaned_prefix = re.sub(
        r"(<\|im_start\|>assistant\n)<think>\n.*?\n</think>\n\n",
        r"\1",
        prefix,
        flags=re.DOTALL,
    )
    return cleaned_prefix + suffix


def verify_exported_samples(
    samples: Sequence[tuple[dict[str, Any], dict[str, Any], list[Path]]],
    *,
    tokenizer: Any | None = None,
    tokenizer_path: Path | None = None,
    verify_ms_swift: bool = False,
    ms_swift_repo: Path | None = None,
    verify_limit: int | None = None,
    image_tok_cache: dict[Path, int] | None = None,
    precomputed_hf: Sequence[tuple[str, int] | None] | None = None,
) -> dict[str, Any]:
    """Verify exported samples against Qwen3.5 Jinja tokenizer and ``ms-swift`` labels."""
    subset = samples[:verify_limit] if verify_limit is not None else samples
    pre_subset = precomputed_hf[: len(subset)] if precomputed_hf is not None else None
    if tokenizer is None and tokenizer_path is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_path), trust_remote_code=True
        )

    cache = image_tok_cache if image_tok_cache is not None else {}
    total_token_lengths: list[int] = []
    exact_matches = 0
    retry_normalized_matches = 0
    masked_segments_checked = 0
    checked = 0

    for idx, (exported_row, qwen_hf_row, img_paths) in enumerate(subset):
        checked += 1
        expected_images = len(exported_row.get("images") or ())
        hf_text: str | None = None

        cached_hf = pre_subset[idx] if pre_subset is not None else None
        if cached_hf is not None:
            hf_text, total_toks = cached_hf
            pad_count = hf_text.count("<|vision_start|><|image_pad|><|vision_end|>")
            if pad_count != expected_images:
                raise AssertionError(
                    f"HF chat_template image pad mismatch: {pad_count} != {expected_images}"
                )
            if "<tool_call>" in hf_text and "<function=" not in hf_text:
                raise AssertionError("Rendered <tool_call> missing <function=...> tag")
            total_token_lengths.append(total_toks)
        elif tokenizer is not None:
            hf_text = tokenizer.apply_chat_template(
                qwen_hf_row["messages"],
                tools=qwen_hf_row["tools"],
                tokenize=False,
                add_generation_prompt=False,
            )
            pad_count = hf_text.count("<|vision_start|><|image_pad|><|vision_end|>")
            if pad_count != expected_images:
                raise AssertionError(
                    f"HF chat_template image pad mismatch: {pad_count} != {expected_images}"
                )
            if "<tool_call>" in hf_text and "<function=" not in hf_text:
                raise AssertionError("Rendered <tool_call> missing <function=...> tag")
            text_toks = len(tokenizer.encode(hf_text, add_special_tokens=False))
            vision_toks = sum(_image_tokens_from_file(p, cache) for p in img_paths)
            total_token_lengths.append(text_toks + vision_toks - expected_images)

        if verify_ms_swift:
            ms_text, segments = render_ms_swift_row_with_qwen3_5_template(
                exported_row, ms_swift_repo=ms_swift_repo
            )
            ms_pad = ms_text.count("<|vision_start|><|image_pad|><|vision_end|>")
            if ms_pad != expected_images:
                raise AssertionError(
                    f"ms-swift image pad mismatch: {ms_pad} != {expected_images}"
                )
            active_segments = [text for text, scale in segments if scale > 0.0]
            if not active_segments:
                raise AssertionError(
                    "ms-swift produced zero supervised assistant tokens"
                )
            if any("<|image_pad|>" in text for text in active_segments):
                raise AssertionError(
                    "ms-swift leaked image tokens into supervised labels"
                )

            expected_masked_msgs = sum(
                1
                for m in exported_row.get("messages") or ()
                if m.get("role") == "assistant" and m.get("loss") is False
            )
            if expected_masked_msgs > 0:
                masked_segments_checked += expected_masked_msgs
                if any("<think>\n\n</think>" in seg for seg in active_segments):
                    raise AssertionError(
                        "Empty <think> block leaked into supervised (loss>0) segments"
                    )

            if hf_text is not None:
                has_validation_retry = any(
                    _is_validation_retry_message(m) for m in qwen_hf_row["messages"]
                )
                if ms_text == hf_text:
                    exact_matches += 1
                elif has_validation_retry and (
                    _strip_thinking_before_last_query(ms_text) == hf_text
                ):
                    retry_normalized_matches += 1
                else:
                    cmp_ms = (
                        _strip_thinking_before_last_query(ms_text)
                        if has_validation_retry
                        else ms_text
                    )
                    diff_idx = next(
                        (i for i, (a, b) in enumerate(zip(cmp_ms, hf_text)) if a != b),
                        min(len(cmp_ms), len(hf_text)),
                    )
                    raise AssertionError(
                        f"ms-swift vs Qwen3.5 HF Jinja mismatch at char {diff_idx}:\n"
                        f"  ms-swift: {cmp_ms[max(0, diff_idx - 80) : diff_idx + 120]!r}\n"
                        f"  hf-jinja: {hf_text[max(0, diff_idx - 80) : diff_idx + 120]!r}"
                    )

    token_stats: dict[str, int] = {}
    if total_token_lengths:
        ordered = sorted(total_token_lengths)
        token_stats = {
            "total_tokens_min": ordered[0],
            "total_tokens_p50": ordered[len(ordered) // 2],
            "total_tokens_p95": ordered[
                min(len(ordered) - 1, int(len(ordered) * 0.95))
            ],
            "total_tokens_max": ordered[-1],
        }
    return {
        "checked": checked,
        "exact_ms_swift_hf_matches": exact_matches,
        "retry_normalized_ms_swift_hf_matches": retry_normalized_matches,
        "masked_prefix_or_retry_turns_verified": masked_segments_checked,
        **token_stats,
    }

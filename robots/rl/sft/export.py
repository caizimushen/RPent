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

"""Two-stage SFT dataset exporter: uniform chain cleaning + format-specific serialization."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from robots.rl.protocol.conversation import (
    IMAGE_PLACEHOLDER_PREFIX,
    count_image_tokens_from_size,
)
from robots.rl.sft.schedule import _atomic_write_json, _atomic_write_text

ExportFormat = Literal["ms_swift", "qwen_hf", "openai_messages"]
HistoryMode = Literal["chains", "full", "compacted", "auto"]

# Tokens that must NEVER appear verbatim inside free-form assistant text/system
# prompts because they corrupt Qwen3.5 turn framing or ms-swift tag splitting.
_SWIFT_MEDIA_TAGS = (
    "<image>",
    "<video>",
    "<audio>",
    "<bbox>",
    "<ref-object>",
    "<cot-process>",
    "<start-image>",
)
_QWEN_CONTROL_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)
_FORBIDDEN_IN_ASSISTANT_CONTENT = (
    *_QWEN_CONTROL_TOKENS,
    *_SWIFT_MEDIA_TAGS,
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
)
_FORBIDDEN_IN_REASONING = (
    *_QWEN_CONTROL_TOKENS,
    *_SWIFT_MEDIA_TAGS,
    "</think>",
)
_INFRA_TERMINATION_REASONS = frozenset(
    {
        "infrastructure_error",
        "context_limit",
        "context_length_exceeded",
        "content_filter",
    }
)
_TOOL_RESULT_CALL_ID_RE = re.compile(r'tool_call_id="([^"]+)"')


@dataclass(frozen=True)
class _CleanToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class _CleanMessage:
    role: Literal["system", "user", "assistant", "tool"]
    text: str | None = None
    # For multimodal user messages: list of ("text", text) or ("image", img_ref)
    parts: tuple[tuple[str, str], ...] | None = None
    reasoning_content: str | None = None
    tool_calls: tuple[_CleanToolCall, ...] = ()
    tool_call_id: str | None = None
    masked: bool = False


@dataclass(frozen=True)
class CleanChain:
    """Uniformly validated, normalized, and masked chain ready for any target format."""

    messages: tuple[_CleanMessage, ...]
    tools: list[dict[str, Any]]
    images_out: list[str]
    image_abs_paths: list[Path]
    metadata: dict[str, Any]


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any] | None:
    if isinstance(raw_args, dict):
        parsed = raw_args
    elif isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            return None
    else:
        return None
    if not isinstance(parsed, dict):
        return None
    try:
        json.dumps(parsed, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return parsed


def _strip_top_level_nulls(args: dict[str, Any]) -> dict[str, Any]:
    """Drop explicit top-level ``None`` params to eliminate Jinja ``None`` vs JSON ``null`` drift."""
    return {k: v for k, v in args.items() if v is not None}


def _check_text_contamination(text: str | None, forbidden: Sequence[str]) -> str | None:
    if not text:
        return None
    for marker in forbidden:
        if marker in text:
            return marker
    return None


def _is_validation_retry_message(msg: dict[str, Any]) -> bool:
    return (
        msg.get("role") == "user"
        and isinstance(msg.get("content"), str)
        and msg["content"].startswith("Validation feedback:\n")
    )


def _normalize_legacy_call_ids(
    raw_messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Map teacher-specific tool_call IDs to deterministic ``call_{turn}_{idx}``."""
    id_map: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    turn_idx = 0
    for msg in raw_messages:
        role = msg.get("role")
        if role == "assistant":
            new_msg = dict(msg)
            tcs = msg.get("tool_calls") or []
            if tcs:
                new_tcs = []
                for idx, tc in enumerate(tcs):
                    old_id = str(tc.get("id") or "")
                    new_id = f"call_{turn_idx}_{idx}"
                    if old_id:
                        id_map[old_id] = new_id
                    new_tcs.append({**tc, "id": new_id})
                new_msg["tool_calls"] = new_tcs
            turn_idx += 1
            out.append(new_msg)
        elif role == "tool":
            new_msg = dict(msg)
            old_id = str(msg.get("tool_call_id") or "")
            if old_id in id_map:
                new_msg["tool_call_id"] = id_map[old_id]
            out.append(new_msg)
        elif role == "user":
            content = msg.get("content")
            if isinstance(content, list) and id_map:
                new_parts = []
                for part in content:
                    if part.get("type") == "text":
                        txt = str(part.get("text", ""))
                        if "tool_call_id=" in txt:
                            txt = _TOOL_RESULT_CALL_ID_RE.sub(
                                lambda m: (
                                    f'tool_call_id="{id_map.get(m.group(1), m.group(1))}"'
                                ),
                                txt,
                            )
                        new_parts.append({**part, "text": txt})
                    else:
                        new_parts.append(part)
                out.append({**msg, "content": new_parts})
            else:
                out.append(dict(msg))
        else:
            out.append(dict(msg))
    return out


def _resolve_image_path(
    fid: str,
    *,
    image_map: dict[str, str],
    traj_dir: Path,
    image_root: Path | None,
) -> tuple[str, Path]:
    rel = image_map.get(fid) or f"images/{fid}.png"
    abs_path = (traj_dir / rel).resolve()
    if image_root is not None:
        try:
            display = str(abs_path.relative_to(image_root.resolve()))
        except ValueError:
            display = str(abs_path)
    else:
        display = str(abs_path)
    return display, abs_path


def _extract_placeholder_fid(url: str) -> str | None:
    if isinstance(url, str) and url.startswith(IMAGE_PLACEHOLDER_PREFIX):
        return url[len(IMAGE_PLACEHOLDER_PREFIX) :]
    return None


def _format_ms_swift_assistant_content(
    content: str | None, reasoning_content: str | None
) -> str:
    """Wrap assistant reasoning in ``<think>...</think>`` matching Qwen3.5 Jinja."""
    reasoning = (reasoning_content or "").strip()
    text = (content or "").strip()
    think_block = (
        f"<think>\n{reasoning}\n</think>" if reasoning else "<think>\n\n</think>"
    )
    if text:
        return f"{think_block}\n\n{text}"
    return f"{think_block}\n\n"


def _image_tokens_from_file(path: Path, cache: dict[Path, int]) -> int:
    cached = cache.get(path)
    if cached is not None:
        return cached
    try:
        with Image.open(path) as img:
            w, h = img.size
        toks = count_image_tokens_from_size(w, h)
    except Exception:
        toks = 256
    cache[path] = toks
    return toks


def _extract_chains(
    trajectory: dict[str, Any],
    *,
    history_mode: HistoryMode,
    split_compaction_chains: bool,
    require_chain_snapshots: bool = True,
) -> tuple[list[dict[str, Any]], str | None]:
    """Select chain specs ``[{"chain_id", "prefix_wire_count", "messages", ...}]``."""
    full_msgs = trajectory.get("full_messages") or []
    compacted_msgs = trajectory.get("compacted_messages") or full_msgs
    compaction_events = trajectory.get("compaction_events") or []
    saved_chains = trajectory.get("chains")

    if split_compaction_chains and history_mode == "chains":
        if isinstance(saved_chains, list) and saved_chains:
            return saved_chains, None
        # Backward compatibility for v2 trajectories: uncompacted episodes have 1 exact chain.
        if not compaction_events:
            return (
                [
                    {
                        "chain_id": 0,
                        "compaction_event_index": None,
                        "prefix_wire_count": 2
                        if len(full_msgs) >= 2
                        else len(full_msgs),
                        "messages": list(full_msgs),
                        "compaction_triggered_after": False,
                    }
                ],
                None,
            )
        if require_chain_snapshots:
            return [], "v2_compacted_missing_chains"
        return (
            [
                {
                    "chain_id": 0,
                    "compaction_event_index": None,
                    "prefix_wire_count": (
                        2 if len(compacted_msgs) >= 2 else len(compacted_msgs)
                    ),
                    "messages": list(compacted_msgs),
                    "compaction_triggered_after": False,
                }
            ],
            None,
        )

    selected = compacted_msgs if history_mode == "compacted" else full_msgs
    return (
        [
            {
                "chain_id": 0,
                "compaction_event_index": None,
                "prefix_wire_count": 2 if len(selected) >= 2 else len(selected),
                "messages": list(selected),
                "compaction_triggered_after": False,
            }
        ],
        None,
    )


def _clean_single_chain(
    *,
    chain: dict[str, Any],
    chain_idx: int,
    num_chains: int,
    is_last_chain: bool,
    trajectory: dict[str, Any],
    traj_dir: Path,
    trim_trailing_non_assistant: bool,
    mask_retry_turns: bool,
    mask_empty_thinking: bool,
    drop_truncated_final_turn: bool,
    strip_null_args: bool,
    normalize_call_ids: bool,
    image_root: Path | None,
    check_images_exist: bool,
) -> tuple[CleanChain | None, str | None]:
    """Stage 1: uniformly validate, clean, mask, and resolve images for one chain."""
    raw_messages = list(chain.get("messages") or [])
    if not raw_messages:
        return None, "empty_chain"

    if normalize_call_ids:
        raw_messages = _normalize_legacy_call_ids(raw_messages)

    prefix_wire_count = int(chain.get("prefix_wire_count") or 0)
    outcome = trajectory.get("outcome") or {}
    if (
        drop_truncated_final_turn
        and is_last_chain
        and outcome.get("termination_reason") == "response_truncated"
    ):
        end = len(raw_messages)
        while end > 0 and raw_messages[end - 1].get("role") != "assistant":
            end -= 1
        if end > 0 and raw_messages[end - 1].get("role") == "assistant":
            raw_messages = raw_messages[: end - 1]

    retry_assistant_indices: set[int] = set()
    if mask_retry_turns:
        for idx, msg in enumerate(raw_messages):
            if (
                msg.get("role") == "assistant"
                and idx + 1 < len(raw_messages)
                and _is_validation_retry_message(raw_messages[idx + 1])
            ):
                retry_assistant_indices.add(idx)

    assistant_masked: dict[int, bool] = {}
    prefix_masked_turns = 0
    retry_masked_turns = 0
    empty_think_masked_turns = 0
    for idx, msg in enumerate(raw_messages):
        if msg.get("role") != "assistant":
            continue
        is_prefix = idx < prefix_wire_count
        is_retry = idx in retry_assistant_indices
        has_thinking = bool((msg.get("reasoning_content") or "").strip())
        is_empty_think = (not is_prefix) and mask_empty_thinking and (not has_thinking)
        masked = is_prefix or is_retry or is_empty_think
        assistant_masked[idx] = masked
        if is_prefix:
            prefix_masked_turns += 1
        elif is_retry:
            retry_masked_turns += 1
        elif is_empty_think:
            empty_think_masked_turns += 1

    if trim_trailing_non_assistant:
        end = len(raw_messages)
        while end > 0:
            role = raw_messages[end - 1].get("role")
            if role != "assistant":
                end -= 1
            elif assistant_masked.get(end - 1, False):
                end -= 1
            else:
                break
        raw_messages = raw_messages[:end]

    supervised_turns = sum(
        1
        for idx, msg in enumerate(raw_messages)
        if msg.get("role") == "assistant" and not assistant_masked.get(idx, False)
    )
    if supervised_turns == 0:
        return None, "zero_supervised_turns"

    tools = list(trajectory.get("tools") or [])
    image_map: dict[str, str] = trajectory.get("images") or {}
    images_out: list[str] = []
    image_abs_paths: list[Path] = []
    clean_msgs: list[_CleanMessage] = []
    turn_counter = 0

    for idx, msg in enumerate(raw_messages):
        role = msg.get("role")
        if role == "system":
            sys_text = str(msg.get("content") or "")
            bad = _check_text_contamination(sys_text, _SWIFT_MEDIA_TAGS)
            if bad is not None:
                return None, f"system_media_tag_contamination:{bad}"
            clean_msgs.append(_CleanMessage(role="system", text=sys_text))
        elif role == "user":
            content = msg.get("content")
            if isinstance(content, str):
                bad = _check_text_contamination(content, _SWIFT_MEDIA_TAGS)
                if bad is not None:
                    return None, f"user_media_tag_contamination:{bad}"
                clean_msgs.append(_CleanMessage(role="user", text=content))
            elif isinstance(content, list):
                parts: list[tuple[str, str]] = []
                for part in content:
                    ptype = part.get("type")
                    if ptype == "text":
                        txt = str(part.get("text", ""))
                        bad = _check_text_contamination(txt, _SWIFT_MEDIA_TAGS)
                        if bad is not None:
                            return None, f"user_media_tag_contamination:{bad}"
                        parts.append(("text", txt))
                    elif ptype == "image_url":
                        fid = _extract_placeholder_fid(
                            (part.get("image_url") or {}).get("url", "")
                        )
                        if fid is None:
                            return None, "invalid_image_placeholder"
                        img_ref, abs_path = _resolve_image_path(
                            fid,
                            image_map=image_map,
                            traj_dir=traj_dir,
                            image_root=image_root,
                        )
                        if check_images_exist and not abs_path.is_file():
                            return None, f"missing_image:{fid}"
                        images_out.append(img_ref)
                        image_abs_paths.append(abs_path)
                        parts.append(("image", img_ref))
                    else:
                        return None, f"unsupported_content_part:{ptype}"
                clean_msgs.append(_CleanMessage(role="user", parts=tuple(parts)))
            else:
                return None, "invalid_user_content"
        elif role == "assistant":
            raw_content = msg.get("content")
            raw_reasoning = msg.get("reasoning_content")
            bad_c = _check_text_contamination(
                raw_content, _FORBIDDEN_IN_ASSISTANT_CONTENT
            )
            if bad_c is not None:
                return None, f"content_special_token_contamination:{bad_c}"
            bad_r = _check_text_contamination(raw_reasoning, _FORBIDDEN_IN_REASONING)
            if bad_r is not None:
                return None, f"reasoning_special_token_contamination:{bad_r}"

            clean_tcs: list[_CleanToolCall] = []
            for tc_idx, tc in enumerate(msg.get("tool_calls") or ()):
                fn = tc.get("function") or {}
                name = fn.get("name")
                parsed_args = _parse_tool_arguments(fn.get("arguments"))
                if not name or parsed_args is None:
                    return None, "malformed_tool_call_arguments"
                if strip_null_args:
                    parsed_args = _strip_top_level_nulls(parsed_args)
                tc_payload = json.dumps(
                    {"name": name, "arguments": parsed_args}, ensure_ascii=False
                )
                bad_tc = _check_text_contamination(tc_payload, _SWIFT_MEDIA_TAGS)
                if bad_tc is not None:
                    return None, f"tool_call_media_tag_contamination:{bad_tc}"
                clean_tcs.append(
                    _CleanToolCall(
                        call_id=str(tc.get("id") or f"call_{turn_counter}_{tc_idx}"),
                        name=str(name),
                        arguments=parsed_args,
                    )
                )

            clean_msgs.append(
                _CleanMessage(
                    role="assistant",
                    text=(raw_content or "").strip(),
                    reasoning_content=(raw_reasoning or "").strip() or None,
                    tool_calls=tuple(clean_tcs),
                    masked=assistant_masked.get(idx, False),
                )
            )
            turn_counter += 1
        elif role == "tool":
            tool_txt = str(msg.get("content") or "")
            bad_t = _check_text_contamination(tool_txt, _SWIFT_MEDIA_TAGS)
            if bad_t is not None:
                return None, f"tool_media_tag_contamination:{bad_t}"
            call_id = str(msg["tool_call_id"]) if msg.get("tool_call_id") else None
            clean_msgs.append(
                _CleanMessage(role="tool", text=tool_txt, tool_call_id=call_id)
            )
        else:
            return None, f"unsupported_role:{role}"

    metadata = {
        "episode_key": trajectory.get("episode_key"),
        "query_id": trajectory.get("query_id"),
        "environment": trajectory.get("environment"),
        "teacher_model": (trajectory.get("model") or {}).get("name"),
        "chain_id": int(chain.get("chain_id", chain_idx)),
        "num_chains": num_chains,
        "supervised_turns": supervised_turns,
        "prefix_masked_turns": prefix_masked_turns,
        "retry_masked_turns": retry_masked_turns,
        "empty_think_masked_turns": empty_think_masked_turns,
        "success": bool(outcome.get("success", False)),
        "turns": int(outcome.get("turns", 0)),
        "termination_reason": outcome.get("termination_reason"),
        "error_kind": outcome.get("error_kind"),
    }
    return (
        CleanChain(
            messages=tuple(clean_msgs),
            tools=tools,
            images_out=images_out,
            image_abs_paths=image_abs_paths,
            metadata=metadata,
        ),
        None,
    )


def _format_ms_swift(
    clean: CleanChain, *, include_metadata: bool
) -> tuple[dict[str, Any] | None, str | None]:
    ms_messages: list[dict[str, Any]] = []
    for msg in clean.messages:
        if msg.role == "system":
            ms_messages.append({"role": "system", "content": msg.text or ""})
        elif msg.role == "user":
            if msg.parts is not None:
                content = "".join(
                    "<image>" if kind == "image" else val for kind, val in msg.parts
                )
            else:
                content = msg.text or ""
            ms_messages.append({"role": "user", "content": content})
        elif msg.role == "assistant":
            asst_entry: dict[str, Any] = {
                "role": "assistant",
                "content": _format_ms_swift_assistant_content(
                    msg.text, msg.reasoning_content
                ),
            }
            if msg.masked:
                asst_entry["loss"] = False
            ms_messages.append(asst_entry)
            for tc in msg.tool_calls:
                tc_entry: dict[str, Any] = {
                    "role": "tool_call",
                    "content": json.dumps(
                        {"name": tc.name, "arguments": tc.arguments},
                        ensure_ascii=False,
                    ),
                }
                if msg.masked:
                    tc_entry["loss"] = False
                ms_messages.append(tc_entry)
        else:
            ms_messages.append({"role": "tool_response", "content": msg.text or ""})

    tag_count = sum(
        m["content"].count("<image>")
        for m in ms_messages
        if isinstance(m.get("content"), str)
    )
    if tag_count != len(clean.images_out):
        return None, f"image_tag_mismatch:{tag_count}!={len(clean.images_out)}"

    sample: dict[str, Any] = {
        "tools": json.dumps(clean.tools, ensure_ascii=False),
        "messages": ms_messages,
        "images": list(clean.images_out),
    }
    if include_metadata:
        sample["metadata"] = dict(clean.metadata)
    return sample, None


def _format_structured_messages(
    clean: CleanChain,
    *,
    export_format: Literal["qwen_hf", "openai_messages"],
    include_metadata: bool,
) -> dict[str, Any]:
    converted: list[dict[str, Any]] = []
    for msg in clean.messages:
        if msg.role == "system":
            converted.append({"role": "system", "content": msg.text or ""})
        elif msg.role == "user":
            if msg.parts is not None:
                parts_out = [
                    (
                        {"type": "text", "text": val}
                        if kind == "text"
                        else (
                            {"type": "image", "image": val}
                            if export_format == "qwen_hf"
                            else {"type": "image_url", "image_url": {"url": val}}
                        )
                    )
                    for kind, val in msg.parts
                ]
                converted.append({"role": "user", "content": parts_out})
            else:
                converted.append({"role": "user", "content": msg.text or ""})
        elif msg.role == "assistant":
            out_msg: dict[str, Any] = {"role": "assistant", "content": msg.text or ""}
            if msg.reasoning_content:
                out_msg["reasoning_content"] = msg.reasoning_content
            if msg.tool_calls:
                out_msg["tool_calls"] = [
                    {
                        "id": tc.call_id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": (
                                tc.arguments
                                if export_format == "qwen_hf"
                                else json.dumps(tc.arguments, ensure_ascii=False)
                            ),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            if msg.masked:
                out_msg["loss"] = False
            converted.append(out_msg)
        else:
            out_tool: dict[str, Any] = {"role": "tool", "content": msg.text or ""}
            if msg.tool_call_id:
                out_tool["tool_call_id"] = msg.tool_call_id
            converted.append(out_tool)

    sample: dict[str, Any] = {
        "tools": list(clean.tools),
        "messages": converted,
        "images": list(clean.images_out),
    }
    if include_metadata:
        sample["metadata"] = dict(clean.metadata)
    return sample


def format_clean_chain(
    clean: CleanChain,
    *,
    export_format: ExportFormat,
    include_metadata: bool = False,
) -> tuple[dict[str, Any] | None, str | None]:
    """Stage 2: serialize a validated ``CleanChain`` into the target SFT format."""
    if export_format == "ms_swift":
        return _format_ms_swift(clean, include_metadata=include_metadata)
    return (
        _format_structured_messages(
            clean, export_format=export_format, include_metadata=include_metadata
        ),
        None,
    )


def clean_trajectory_chains(
    trajectory: dict[str, Any],
    *,
    traj_dir: Path,
    history_mode: HistoryMode = "chains",
    split_compaction_chains: bool = True,
    require_chain_snapshots: bool = True,
    trim_trailing_non_assistant: bool = True,
    mask_retry_turns: bool = True,
    mask_empty_thinking: bool = True,
    drop_truncated_final_turn: bool = True,
    strip_null_args: bool = True,
    normalize_call_ids: bool = True,
    image_root: Path | None = None,
    check_images_exist: bool = True,
) -> tuple[list[CleanChain], Counter[str]]:
    """Extract and uniformly clean all chains of a trajectory once."""
    drops: Counter[str] = Counter()
    chains, extract_err = _extract_chains(
        trajectory,
        history_mode=history_mode,
        split_compaction_chains=split_compaction_chains,
        require_chain_snapshots=require_chain_snapshots,
    )
    if extract_err is not None:
        drops[extract_err] += 1
        return [], drops

    cleaned: list[CleanChain] = []
    num_chains = len(chains)
    for chain_idx, chain in enumerate(chains):
        clean, drop_reason = _clean_single_chain(
            chain=chain,
            chain_idx=chain_idx,
            num_chains=num_chains,
            is_last_chain=(chain_idx == num_chains - 1),
            trajectory=trajectory,
            traj_dir=traj_dir,
            trim_trailing_non_assistant=trim_trailing_non_assistant,
            mask_retry_turns=mask_retry_turns,
            mask_empty_thinking=mask_empty_thinking,
            drop_truncated_final_turn=drop_truncated_final_turn,
            strip_null_args=strip_null_args,
            normalize_call_ids=normalize_call_ids,
            image_root=image_root,
            check_images_exist=check_images_exist,
        )
        if clean is None:
            drops[drop_reason or "unknown"] += 1
            continue
        cleaned.append(clean)
    return cleaned, drops


def convert_trajectory_to_samples(
    trajectory: dict[str, Any],
    *,
    traj_dir: Path,
    export_format: ExportFormat = "ms_swift",
    history_mode: HistoryMode = "chains",
    split_compaction_chains: bool = True,
    require_chain_snapshots: bool = True,
    trim_trailing_non_assistant: bool = True,
    mask_retry_turns: bool = True,
    mask_empty_thinking: bool = True,
    drop_truncated_final_turn: bool = True,
    strip_null_args: bool = True,
    normalize_call_ids: bool = True,
    image_root: Path | None = None,
    check_images_exist: bool = True,
    include_metadata: bool = False,
) -> tuple[list[tuple[dict[str, Any], list[Path]]], Counter[str]]:
    """Convert one ``trajectory.json`` into 1+ chain-split SFT samples."""
    cleaned_chains, drops = clean_trajectory_chains(
        trajectory,
        traj_dir=traj_dir,
        history_mode=history_mode,
        split_compaction_chains=split_compaction_chains,
        require_chain_snapshots=require_chain_snapshots,
        trim_trailing_non_assistant=trim_trailing_non_assistant,
        mask_retry_turns=mask_retry_turns,
        mask_empty_thinking=mask_empty_thinking,
        drop_truncated_final_turn=drop_truncated_final_turn,
        strip_null_args=strip_null_args,
        normalize_call_ids=normalize_call_ids,
        image_root=image_root,
        check_images_exist=check_images_exist,
    )
    results: list[tuple[dict[str, Any], list[Path]]] = []
    for clean in cleaned_chains:
        sample, err = format_clean_chain(
            clean, export_format=export_format, include_metadata=include_metadata
        )
        if sample is None:
            drops[err or "unknown"] += 1
            continue
        results.append((sample, clean.image_abs_paths))
    return results, drops


def convert_trajectory(
    trajectory: dict[str, Any],
    *,
    traj_dir: Path,
    export_format: ExportFormat = "ms_swift",
    history_mode: HistoryMode = "full",
    max_seq_tokens: int | None = None,
    trim_trailing_non_assistant: bool = True,
    mask_retry_turns: bool = True,
    image_root: Path | None = None,
    check_images_exist: bool = True,
    include_metadata: bool = False,
) -> tuple[dict[str, Any] | None, str | None]:
    """Backwards-compatible single-sample converter wrapper."""
    del max_seq_tokens
    rows, drops = convert_trajectory_to_samples(
        trajectory,
        traj_dir=traj_dir,
        export_format=export_format,
        history_mode=history_mode,
        split_compaction_chains=(history_mode == "chains"),
        require_chain_snapshots=False,
        trim_trailing_non_assistant=trim_trailing_non_assistant,
        mask_retry_turns=mask_retry_turns,
        image_root=image_root,
        check_images_exist=check_images_exist,
        include_metadata=include_metadata,
    )
    if not rows:
        reason = next(iter(drops), "no_samples")
        return None, reason
    return rows[0][0], None


def discover_trajectory_files(input_dirs: Sequence[Path]) -> list[Path]:
    """Find all ``trajectory.json`` files under one or more collector output dirs."""
    seen: dict[Path, Path] = {}
    for root in input_dirs:
        if root.is_file() and root.name == "trajectory.json":
            seen.setdefault(root.resolve(), root)
        elif root.is_dir():
            if (root / "trajectory.json").is_file():
                p = root / "trajectory.json"
                seen.setdefault(p.resolve(), p)
            else:
                for p in sorted(root.rglob("trajectory.json")):
                    seen.setdefault(p.resolve(), p)
    return sorted(seen.values())


def main() -> None:
    from robots.rl.sft.verify import verify_exported_samples

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more rollout output directories (or trajectory.json files)",
    )
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument(
        "--format",
        choices=("ms_swift", "qwen_hf", "openai_messages"),
        default="ms_swift",
        help="Target SFT schema (default: ms_swift for Qwen3.5-4B)",
    )
    parser.add_argument(
        "--history-mode",
        choices=("chains", "full", "compacted", "auto"),
        default="chains",
        help="Export compaction-split chains (default, RL-aligned), full, or compacted",
    )
    parser.add_argument(
        "--split-compaction-chains",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Split compacted episodes into multiple chain samples with loss=False on prefix (default: true)",
    )
    parser.add_argument(
        "--require-chain-snapshots",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop v2 compacted trajectories lacking per-chain snapshots (default: true)",
    )
    parser.add_argument(
        "--max-seq-tokens",
        type=int,
        default=65536,
        help="Drop exported chains exceeding this exact multimodal token count (when --verify-tokenizer is set)",
    )
    parser.add_argument("--only-success", action="store_true")
    parser.add_argument("--drop-truncated", action="store_true")
    parser.add_argument(
        "--drop-truncated-final-turn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop the incomplete final assistant turn on response_truncated episodes (default: true)",
    )
    parser.add_argument(
        "--drop-infra-errors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop episodes terminated by infrastructure/context/content_filter errors (default: true)",
    )
    parser.add_argument("--drop-malformed-tool-calls", action="store_true")
    parser.add_argument(
        "--trim-trailing-non-assistant",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Trim trailing non-assistant and trailing loss=False assistant turns (default: true)",
    )
    parser.add_argument(
        "--mask-retry-turns",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Set loss=false on invalid assistant/tool_call turns followed by Validation feedback (default: true)",
    )
    parser.add_argument(
        "--mask-empty-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Set loss=false on non-prefix turns lacking reasoning_content (default: true)",
    )
    parser.add_argument(
        "--strip-null-args",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Strip explicit top-level null tool arguments to prevent Jinja None vs null drift (default: true)",
    )
    parser.add_argument(
        "--normalize-call-ids",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize tool_call_ids to deterministic call_{turn}_{idx} (default: true)",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Optional root directory to store relative image paths (for ROOT_IMAGE_DIR)",
    )
    parser.add_argument("--include-metadata", action="store_true")
    parser.add_argument(
        "--verify-tokenizer",
        type=Path,
        default=None,
        help="Path to Qwen3.5 tokenizer/model dir for exact length filtering and HF Jinja check",
    )
    parser.add_argument(
        "--verify-ms-swift",
        action="store_true",
        help="Verify exported ms_swift rows with ms-swift Qwen3_5Template + loss mask checks",
    )
    parser.add_argument(
        "--ms-swift-repo",
        type=Path,
        default=None,
        help="Optional path to cloned ms-swift repo if not installed in venv",
    )
    parser.add_argument("--verify-limit", type=int, default=None)
    args = parser.parse_args()

    tokenizer = None
    if args.verify_tokenizer is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(args.verify_tokenizer), trust_remote_code=True
        )

    traj_files = discover_trajectory_files(args.input_dirs)
    drop_counts: Counter[str] = Counter()
    env_counts: Counter[str] = Counter()
    teacher_counts: Counter[str] = Counter()
    image_tok_cache: dict[Path, int] = {}
    episodes_exported = 0
    episodes_compacted_split = 0
    success_samples = 0

    exported_rows: list[dict[str, Any]] = []
    verify_triples: list[tuple[dict[str, Any], dict[str, Any], list[Path]]] = []
    precomputed_hf: list[tuple[str, int] | None] = []
    verify_cap = args.verify_limit

    for traj_path in traj_files:
        try:
            traj = json.loads(traj_path.read_text(encoding="utf-8"))
        except Exception:
            drop_counts["corrupt_json"] += 1
            continue
        outcome = traj.get("outcome") or {}
        term_reason = outcome.get("termination_reason")
        if args.only_success and not outcome.get("success"):
            drop_counts["not_success"] += 1
            continue
        if args.drop_infra_errors and (
            term_reason in _INFRA_TERMINATION_REASONS
            or outcome.get("error_kind") == "tool_transport"
        ):
            drop_counts[
                f"infra_or_abort:{term_reason or outcome.get('error_kind')}"
            ] += 1
            continue
        if args.drop_truncated and term_reason == "response_truncated":
            drop_counts["response_truncated"] += 1
            continue
        if args.drop_malformed_tool_calls and outcome.get("error_kind") in {
            "tool_name",
            "tool_arguments",
        }:
            drop_counts["malformed_tool_call"] += 1
            continue

        cleaned_chains, chain_drops = clean_trajectory_chains(
            traj,
            traj_dir=traj_path.parent,
            history_mode=args.history_mode,
            split_compaction_chains=args.split_compaction_chains,
            require_chain_snapshots=args.require_chain_snapshots,
            trim_trailing_non_assistant=args.trim_trailing_non_assistant,
            mask_retry_turns=args.mask_retry_turns,
            mask_empty_thinking=args.mask_empty_thinking,
            drop_truncated_final_turn=args.drop_truncated_final_turn,
            strip_null_args=args.strip_null_args,
            normalize_call_ids=args.normalize_call_ids,
            image_root=args.image_root,
            check_images_exist=True,
        )
        drop_counts.update(chain_drops)
        if not cleaned_chains:
            continue

        need_hf = tokenizer is not None or args.verify_ms_swift
        kept_from_ep = 0
        for clean in cleaned_chains:
            sample, fmt_err = format_clean_chain(
                clean, export_format=args.format, include_metadata=args.include_metadata
            )
            if sample is None:
                drop_counts[fmt_err or "unknown"] += 1
                continue

            hf_row: dict[str, Any] | None = None
            hf_rendered: tuple[str, int] | None = None
            if need_hf:
                hf_row = (
                    sample
                    if args.format == "qwen_hf" and not args.include_metadata
                    else _format_structured_messages(
                        clean, export_format="qwen_hf", include_metadata=False
                    )
                )
                if tokenizer is not None and args.max_seq_tokens is not None:
                    hf_text = tokenizer.apply_chat_template(
                        hf_row["messages"],
                        tools=hf_row["tools"],
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                    text_toks = len(tokenizer.encode(hf_text, add_special_tokens=False))
                    vision_toks = sum(
                        _image_tokens_from_file(p, image_tok_cache)
                        for p in clean.image_abs_paths
                    )
                    total_toks = text_toks + vision_toks - len(clean.image_abs_paths)
                    if total_toks > args.max_seq_tokens:
                        drop_counts[
                            f"exceeds_max_seq_tokens:{args.max_seq_tokens}"
                        ] += 1
                        continue
                    hf_rendered = (hf_text, total_toks)

            exported_rows.append(sample)
            kept_from_ep += 1
            env_counts[str(traj.get("environment") or "unknown")] += 1
            teacher_counts[str((traj.get("model") or {}).get("name") or "unknown")] += 1
            if outcome.get("success"):
                success_samples += 1
            if (
                need_hf
                and hf_row is not None
                and (verify_cap is None or len(verify_triples) < verify_cap)
            ):
                verify_triples.append((sample, hf_row, clean.image_abs_paths))
                precomputed_hf.append(hf_rendered)

        if kept_from_ep > 0:
            episodes_exported += 1
            if kept_from_ep > 1:
                episodes_compacted_split += 1

    verify_summary: dict[str, Any] = {}
    if verify_triples:
        verify_summary = verify_exported_samples(
            verify_triples,
            tokenizer=tokenizer,
            verify_ms_swift=args.verify_ms_swift and args.format == "ms_swift",
            ms_swift_repo=args.ms_swift_repo,
            verify_limit=args.verify_limit,
            image_tok_cache=image_tok_cache,
            precomputed_hf=precomputed_hf,
        )

    jsonl_payload = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in exported_rows
    )
    _atomic_write_text(args.output_jsonl, jsonl_payload)

    stats = {
        "format": args.format,
        "history_mode": args.history_mode,
        "split_compaction_chains": args.split_compaction_chains,
        "input_trajectories": len(traj_files),
        "episodes_exported": episodes_exported,
        "episodes_split_into_multiple_chains": episodes_compacted_split,
        "exported_samples": len(exported_rows),
        "exported_success_samples": success_samples,
        "by_environment": dict(env_counts),
        "by_teacher": dict(teacher_counts),
        "dropped": dict(drop_counts),
        "verification": verify_summary,
    }
    stats_path = args.output_jsonl.with_suffix(".stats.json")
    _atomic_write_json(stats_path, stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))

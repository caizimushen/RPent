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

"""SFT export CLI and backward-compatible re-export facade.

Implementation lives in ``robots.rl.sft.{export,verify}``.
"""

from __future__ import annotations

from robots.rl.sft.export import (
    _FORBIDDEN_IN_ASSISTANT_CONTENT,
    _FORBIDDEN_IN_REASONING,
    _INFRA_TERMINATION_REASONS,
    _QWEN_CONTROL_TOKENS,
    _SWIFT_MEDIA_TAGS,
    CleanChain,
    ExportFormat,
    HistoryMode,
    _check_text_contamination,
    _clean_single_chain,
    _extract_chains,
    _extract_placeholder_fid,
    _format_ms_swift_assistant_content,
    _image_tokens_from_file,
    _is_validation_retry_message,
    _normalize_legacy_call_ids,
    _parse_tool_arguments,
    _resolve_image_path,
    _strip_top_level_nulls,
    clean_trajectory_chains,
    convert_trajectory,
    convert_trajectory_to_samples,
    discover_trajectory_files,
    format_clean_chain,
    main,
)
from robots.rl.sft.verify import (
    _strip_thinking_before_last_query,
    render_ms_swift_row_with_qwen3_5_template,
    verify_exported_samples,
)

__all__ = [
    "CleanChain",
    "ExportFormat",
    "HistoryMode",
    "_FORBIDDEN_IN_ASSISTANT_CONTENT",
    "_FORBIDDEN_IN_REASONING",
    "_INFRA_TERMINATION_REASONS",
    "_QWEN_CONTROL_TOKENS",
    "_SWIFT_MEDIA_TAGS",
    "_check_text_contamination",
    "_clean_single_chain",
    "_extract_chains",
    "_extract_placeholder_fid",
    "_format_ms_swift_assistant_content",
    "_image_tokens_from_file",
    "_is_validation_retry_message",
    "_normalize_legacy_call_ids",
    "_parse_tool_arguments",
    "_resolve_image_path",
    "_strip_thinking_before_last_query",
    "_strip_top_level_nulls",
    "clean_trajectory_chains",
    "convert_trajectory",
    "convert_trajectory_to_samples",
    "discover_trajectory_files",
    "format_clean_chain",
    "main",
    "render_ms_swift_row_with_qwen3_5_template",
    "verify_exported_samples",
]

if __name__ == "__main__":
    main()

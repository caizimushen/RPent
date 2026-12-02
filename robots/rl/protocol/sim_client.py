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

"""Unified async HTTP client for SimPoolManager and SimPoolRouter."""

from __future__ import annotations

import asyncio
import base64
import json
import random
from typing import Any

import httpx

from robots.rl.protocol.wire import BINARY_EXECUTE_MEDIA_TYPE, unpack_execute_response


class SimPoolClientError(RuntimeError):
    """Typed infrastructure error raised by ``SimPoolClient``."""

    def __init__(self, message: str, *, kind: str) -> None:
        super().__init__(message)
        self.kind = kind


def _retry_delay_s(attempt: int, base_s: float = 2.0, cap_s: float = 30.0) -> float:
    return min(cap_s, base_s * (2**attempt)) * random.uniform(0.8, 1.2)


def _decode_binary_or_json_images(
    resp: httpx.Response,
) -> tuple[dict[str, Any], list[bytes]]:
    if BINARY_EXECUTE_MEDIA_TYPE in resp.headers.get("content-type", ""):
        return unpack_execute_response(resp.content)
    data = resp.json()
    images = [base64.b64decode(b64) for b64 in data.get("images_b64") or ()]
    return data, images


class SimPoolClient:
    """Thin async client shared by RPent standalone rollout and RLinf."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        *,
        close_timeout_s: float = 30.0,
    ) -> None:
        self._client = http_client
        self._close_timeout_s = close_timeout_s

    async def open_session(
        self,
        endpoint: str,
        task: dict[str, Any],
        *,
        cohort_id: str | None = None,
        max_episode_steps: int = 10000,
        image_size: int | None = None,
        max_actions_per_call: int = 3,
        reasoning: bool = True,
        include_jaw_mm: bool = True,
        record_artifacts: bool = False,
        output_dir: str | None = None,
        max_infra_retries: int = 0,
        retry_base_s: float = 2.0,
        open_timeout_s: float | None = None,
    ) -> tuple[dict[str, Any], list[bytes]]:
        """Open a simulator session with ``fallback_seeds`` and optional infra retries."""
        base_seed = task.get("seed", task.get("init_state_id"))
        seeds = [base_seed, *(task.get("fallback_seeds") or ())]
        env_name = str(task.get("environment") or "")
        url = f"{endpoint.rstrip('/')}/sessions/open"
        last_exc: Exception | None = None
        post_kwargs: dict[str, Any] = {}
        if open_timeout_s is not None:
            post_kwargs["timeout"] = httpx.Timeout(
                connect=30.0, read=float(open_timeout_s), write=120.0, pool=60.0
            )

        for infra_attempt in range(max_infra_retries + 1):
            for seed in seeds:
                attempt_task = dict(task)
                if seed is not None:
                    attempt_task["seed"] = seed
                    # RoboDojo uses init_state_id to denote scene layout rather than seed.
                    if "init_state_id" in attempt_task and env_name != "robodojo":
                        attempt_task["init_state_id"] = seed
                payload: dict[str, Any] = {
                    "task": attempt_task,
                    "max_episode_steps": max_episode_steps,
                    "image_size": image_size,
                    "max_actions_per_call": max_actions_per_call,
                    "reasoning": reasoning,
                    "include_jaw_mm": include_jaw_mm,
                    "record_artifacts": record_artifacts,
                    "output_dir": output_dir
                    if (record_artifacts and output_dir)
                    else None,
                }
                if cohort_id is not None:
                    payload["cohort_id"] = cohort_id
                try:
                    resp = await self._client.post(
                        url,
                        json=payload,
                        headers={"Accept": BINARY_EXECUTE_MEDIA_TYPE},
                        **post_kwargs,
                    )
                    if resp.status_code >= 400:
                        raise httpx.HTTPStatusError(
                            f"HTTP {resp.status_code} on {url}: {resp.text[:300]}",
                            request=resp.request,
                            response=resp,
                        )
                    return _decode_binary_or_json_images(resp)
                except (httpx.HTTPError, OSError, ValueError) as exc:
                    last_exc = exc
            if infra_attempt < max_infra_retries:
                await asyncio.sleep(_retry_delay_s(infra_attempt, base_s=retry_base_s))

        label = task.get("task_name") or task.get("suite") or env_name or "unknown"
        err_detail = (
            f"{type(last_exc).__name__}: {last_exc}"
            if last_exc is not None
            else "unknown error"
        )
        raise SimPoolClientError(
            f"SimPoolServer open failed for {label}: {err_detail}",
            kind="env_setup",
        ) from last_exc

    async def execute(
        self,
        endpoint: str,
        session_id: str,
        name: str,
        arguments: dict[str, Any],
        *,
        finalize: bool = False,
    ) -> tuple[dict[str, Any], list[bytes]]:
        """Execute a tool call or request evaluator finalization over binary HTTP."""
        url = f"{endpoint.rstrip('/')}/sessions/{session_id}/execute"
        payload: dict[str, Any] = {"name": name, "arguments": arguments}
        if finalize:
            payload["finalize"] = True
        try:
            resp = await self._client.post(
                url,
                json=payload,
                headers={"Accept": BINARY_EXECUTE_MEDIA_TYPE},
            )
            if resp.status_code >= 400:
                raise httpx.HTTPStatusError(
                    f"HTTP {resp.status_code} on {url}: {resp.text[:300]}",
                    request=resp.request,
                    response=resp,
                )
            return _decode_binary_or_json_images(resp)
        except (httpx.HTTPError, OSError, ValueError) as exc:
            raise SimPoolClientError(
                f"SimPoolServer execute failed ({name}): {type(exc).__name__}: {exc}",
                kind="tool_infrastructure",
            ) from exc

    async def finalize_episode(
        self, endpoint: str, session_id: str
    ) -> tuple[str, int, bool]:
        """Collect the case verifier's verdict, control steps, and truncation flag."""
        try:
            receipt, _ = await self.execute(
                endpoint, session_id, "finish", {}, finalize=True
            )
            if error := receipt.get("infrastructure_error"):
                raise ValueError(f"Verifier reported an infrastructure error: {error}")
            terminal = json.loads(receipt["text"])
            verdict = terminal["verdict"]
            steps = terminal["env_steps"]
            truncated = receipt["truncated"]
            if (
                receipt.get("done") is not True
                or verdict not in {"success", "failure", "inconclusive"}
                or receipt.get("success") is not (verdict == "success")
                or type(steps) is not int
                or steps < 0
                or not isinstance(truncated, bool)
            ):
                raise ValueError("Expected a valid native terminal verdict")
            return verdict, steps, truncated
        except (SimPoolClientError, ValueError, TypeError, KeyError) as exc:
            raise SimPoolClientError(
                f"Final verification failed: {exc}", kind="verify"
            ) from exc

    async def close_session(self, endpoint: str, session_id: str) -> None:
        """Best-effort close of a simulator session."""
        await self._client.post(
            f"{endpoint.rstrip('/')}/sessions/{session_id}/close",
            json={},
            timeout=self._close_timeout_s,
        )

    async def close_cohort(self, endpoint: str, cohort_id: str) -> dict[str, Any]:
        resp = await self._client.post(
            f"{endpoint.rstrip('/')}/cohorts/{cohort_id}/close",
            json={},
            timeout=self._close_timeout_s,
        )
        resp.raise_for_status()
        return resp.json()

    async def health(self, endpoint: str) -> dict[str, Any]:
        resp = await self._client.get(
            f"{endpoint.rstrip('/')}/health",
            timeout=self._close_timeout_s,
        )
        resp.raise_for_status()
        return resp.json()

    async def lifecycle(
        self, endpoint: str, action: str, *, timeout_s: float = 300.0
    ) -> dict[str, Any]:
        resp = await self._client.post(
            f"{endpoint.rstrip('/')}/pool/{action}",
            json={},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        return resp.json()

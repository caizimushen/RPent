# Copyright 2026 The RPent Authors.
"""Verify that recovery never executes an incomplete decision or extends the turn budget."""

import asyncio
import json

import httpx
import pytest

from robots.rl import rollout


@pytest.mark.parametrize(
    ("first_finish", "recover", "limit", "second_finish", "want_success", "want_turns"),
    [
        ("length", True, 2, "tool_calls", True, 2),
        ("stop", True, 2, "tool_calls", True, 2),
        ("length", True, 1, "tool_calls", False, 1),
        ("stop", True, 10, "stop", False, 2),
        ("length", True, 10, "length", False, 2),
        ("length", False, 10, "tool_calls", False, 1),
    ],
)
def test_incomplete_decision_recovery(
    tmp_path, first_finish, recover, limit, second_finish, want_success, want_turns
):
    prompt_rounds = []
    executed = []
    schema = {
        "type": "function",
        "function": {"name": "view_env", "parameters": {"type": "object"}},
    }

    def respond(request):
        body = json.loads(request.content)
        path = request.url.path
        if path == "/sessions/open":
            return httpx.Response(
                200,
                json={
                    "session_id": "pilot",
                    "system_prompt": "Use one tool.",
                    "user_message": "Inspect.",
                    "initial_observation": "{}",
                    "tools": [schema],
                    "environment": "robodojo",
                    "done": False,
                    "success": False,
                    "truncated": False,
                },
            )
        if path == "/chat/completions":
            prompt_rounds.append(body["messages"])
            finish = first_finish if len(prompt_rounds) == 1 else second_finish
            msg = {"content": "finished" if finish == "stop" else None}
            if finish in ("length", "tool_calls"):
                msg["tool_calls"] = [
                    {
                        "type": "function",
                        "id": "cut" if finish == "length" else "complete",
                        "function": {
                            "name": "view_env",
                            "arguments": "{" if finish == "length" else "{}",
                        },
                    }
                ]
            return httpx.Response(
                200, json={"choices": [{"finish_reason": finish, "message": msg}]}
            )
        if path.endswith("/execute"):
            executed.append(body)
            return httpx.Response(
                200,
                json={"text": "{}", "success": True, "done": True, "truncated": False},
            )
        assert path.endswith("/close")
        return httpx.Response(200, json={})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            outcome, _ = await rollout.run_episode(
                model_url="http://model",
                model_name="test",
                sim_url="http://sim",
                task={"seed": 0},
                max_turns=limit,
                recover_incomplete_decisions=recover,
                client=client,
                output_dir=tmp_path,
            )
            return outcome

    outcome = asyncio.run(run())
    assert outcome["success"] is want_success
    assert outcome["turns"] == len(prompt_rounds) == want_turns
    assert len(executed) == int(want_success)
    if want_turns == 2:
        assert prompt_rounds[1][-1]["role"] == "user"
        assert all(not message.get("tool_calls") for message in prompt_rounds[1])
        assert len(outcome["recovery_turns"]) == 1
        saved = json.loads((tmp_path / "trajectory.json").read_text())
        assert prompt_rounds[1][-1] in saved["full_messages"]

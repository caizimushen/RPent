# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise the model stopping boundary against the RoboUniverse native grader."""

import asyncio
import json
import subprocess
import sys

import httpx
import pytest

from robots.rl.protocol.wire import BINARY_EXECUTE_MEDIA_TYPE, pack_execute_response
from robots.rl.rollout import run_episode


def test_standalone_validation_uses_the_active_action_schema():
    script = (
        "import sys\n"
        "from robots.rl.protocol.validation import argument_hint\n"
        "assert 'robots.rl.envs.registry' not in sys.modules\n"
        "hint = argument_hint('execute_actions', 'robouniverse')\n"
        "assert 'declared actions' in hint and 'move_to' not in hint\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    ("confirm", "replies", "stop", "corrections", "verdict", "steps", "truncated"),
    [
        (False, ["text"], "planner_completed", 0, "inconclusive", 0, False),
        (True, ["text", "text"], "planner_completed", 1, "inconclusive", 0, False),
        (True, ["text", "view_env"], "request_limit", 1, "inconclusive", 0, False),
        (True, ["view_env"], "request_limit", 0, "inconclusive", 0, False),
        (True, ["finish"], "request_limit", 0, "inconclusive", 0, False),
        (True, ["finish", "text", "finish"], "model_finish", 1, "success", 0, False),
        (
            False,
            ["execute_actions"],
            "environment_step_limit",
            0,
            "success",
            600,
            False,
        ),
        (False, ["execute_actions"], "environment_step_limit", 0, "failure", 600, True),
        (False, ["length"], "response_truncated", 0, "success", 0, False),
    ],
)
def test_native_grade_after_stop(
    confirm, replies, stop, corrections, verdict, steps, truncated, tmp_path
):
    tool_names = ("view_env", "finish", "execute_actions")
    terminal_reply = {
        "text": json.dumps({"verdict": verdict, "env_steps": steps}),
        "done": True,
        "success": verdict == "success",
        "truncated": truncated,
    }
    events = []
    requests = []
    reply_iter = iter(replies)
    enable_recovery = confirm and replies == ["text", "text"]

    def handler(request):
        body = json.loads(request.content)
        if request.url.host == "model.test":
            assert "Authorization" in request.headers
            requests.append(body["messages"])
            answer = next(reply_iter)
            msg = {"role": "assistant", "content": "I will look."}
            finish_reason = "length" if answer == "length" else "stop"
            if answer in tool_names:
                finish_reason = "tool_calls"
                msg["tool_calls"] = [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": answer, "arguments": "{}"},
                    }
                ]
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": finish_reason,
                            "message": msg,
                        }
                    ]
                },
            )
        assert "Authorization" not in request.headers
        if request.url.path == "/sessions/open":
            assert body["max_episode_steps"] == 600
            return httpx.Response(
                200,
                json={
                    "session_id": "x",
                    "environment": "robouniverse",
                    "finalize_on_exit": True,
                    "init_state_id": 0,
                    "done": False,
                    "success": False,
                    "truncated": False,
                    "initial_observation": "{}",
                    "system_prompt": "System",
                    "user_message": "Goal",
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": n,
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                        for n in tool_names
                    ],
                },
            )
        if request.url.path.endswith("/close"):
            events.append("close")
            return httpx.Response(200, json={})
        assert request.url.path == "/sessions/x/execute"
        if body.get("finalize"):
            assert body == {"name": "finish", "arguments": {}, "finalize": True}
            assert request.headers["Accept"] == BINARY_EXECUTE_MEDIA_TYPE
            events.append("grade")
            return httpx.Response(
                200,
                content=pack_execute_response(terminal_reply, []),
                headers={"Content-Type": BINARY_EXECUTE_MEDIA_TYPE},
            )
        assert "finalize" not in body
        name = body["name"]
        events.append(name)
        if name == "execute_actions" or (
            name == "finish" and (not confirm or events.count("finish") == 2)
        ):
            return httpx.Response(200, json=terminal_reply)
        return httpx.Response(
            200,
            json={"text": "{}", "done": False, "success": False, "truncated": False},
        )

    async def check():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await run_episode(
                model_url="http://model.test",
                sim_url="http://sim.test",
                model_name="fixture",
                api_key="fixture",
                task={
                    "environment": "robouniverse",
                    "case": "test",
                    "seed": 0,
                    "confirm_finish": confirm,
                },
                thinking=False,
                recover_incomplete_decisions=enable_recovery,
                max_turns=len(replies) + (stop == "planner_completed"),
                max_episode_steps=600,
                output_dir=tmp_path,
                client=client,
            )

    outcome, _ = asyncio.run(check())
    model_tools = [answer for answer in replies if answer in tool_names]
    assert events == [*model_tools, "grade", "close"]
    assert outcome["native_verdict"] == verdict
    assert outcome["success"] is (verdict == "success")
    assert outcome["env_steps"] == steps and outcome["truncated"] is truncated
    assert outcome["planner_stop_reason"] == stop
    termination = (
        "success" if verdict == "success" and stop != "response_truncated" else stop
    )
    assert outcome["termination_reason"] == termination
    assert outcome["turns"] == len(replies)
    assert outcome["no_tool_corrections"] == corrections
    if enable_recovery:
        assert outcome["recovery_turns"] == {"planner_completed": 1}

    trajectory = json.loads((tmp_path / "trajectory.json").read_text())
    assert trajectory["outcome"] == outcome
    messages = trajectory["full_messages"]
    assert sum(message["role"] == "tool" for message in messages) == len(model_tools)
    if corrections:
        feedback = requests[replies.index("text") + 1][-1]
        assert feedback["role"] == "user"
        assert "tool" in feedback["content"].lower()
        assert messages.count(feedback) == 1

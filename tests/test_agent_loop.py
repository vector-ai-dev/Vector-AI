import json

from agent.agent import VECTORAgent
from agent.controller import ToolController
from agent.loop import VECTORAgentLoop


class FakeInference:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.step = 0

    def generate(self, messages):
        return next(self.responses)


def make_loop(tmp_path, responses, enable_tools=True):
    agent = VECTORAgent(tmp_path)
    controller = ToolController(agent)
    inference = FakeInference(responses)

    return VECTORAgentLoop(
        inference,
        controller,
        enable_tools=enable_tools,
    )


def test_model_can_inspect_project(tmp_path):
    loop = make_loop(
        tmp_path,
        [
            '{"tool":"inspect_project","arguments":{}}',
            "I inspected the project. It is currently empty.",
        ],
    )

    result = loop.run("Inspect my project.")

    assert result["status"] == "completed"
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["result"]["status"] == "success"


def test_tool_execution_can_be_disabled(tmp_path):
    loop = make_loop(
        tmp_path,
        ['{"tool":"inspect_project","arguments":{}}'],
        enable_tools=False,
    )

    result = loop.run("Inspect my project.")

    assert result["status"] == "tools_disabled"


def test_file_write_stops_for_approval(tmp_path):
    request = {
        "tool": "write_file",
        "arguments": {
            "path": "example.py",
            "content": "print('hello')",
        },
    }

    loop = make_loop(
        tmp_path,
        [json.dumps(request)],
    )

    result = loop.run("Create example.py.")

    assert result["status"] == "approval_required"
    assert not (tmp_path / "example.py").exists()


def test_normal_response_finishes(tmp_path):
    loop = make_loop(
        tmp_path,
        ["Hello! I am VECTOR."],
    )

    result = loop.run("Say hello.")

    assert result["status"] == "completed"
    assert result["response"] == "Hello! I am VECTOR."
    assert result["tool_calls"] == []

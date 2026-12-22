import pytest

from agent.agent import VECTORAgent
from agent.controller import ToolController


@pytest.fixture
def controller(tmp_path):
    agent = VECTORAgent(tmp_path)
    return ToolController(agent)


def test_inspect_project(controller):
    result = controller.execute({
        "tool": "inspect_project",
        "arguments": {},
    })

    assert result["status"] == "success"
    assert result["tool"] == "inspect_project"


def test_read_file(controller, tmp_path):
    (tmp_path / "example.py").write_text(
        "print('VECTOR')",
        encoding="utf-8",
    )

    result = controller.execute({
        "tool": "read_file",
        "arguments": {"path": "example.py"},
    })

    assert result["result"] == "print('VECTOR')"


def test_write_requires_approval(controller):
    result = controller.execute({
        "tool": "write_file",
        "arguments": {
            "path": "example.py",
            "content": "print('VECTOR')",
        },
    })

    assert result["status"] == "approval_required"


def test_write_with_approval(controller, tmp_path):
    result = controller.execute({
        "tool": "write_file",
        "arguments": {
            "path": "example.py",
            "content": "print('VECTOR')",
        },
    }, approved=True)

    assert result["status"] == "success"
    assert (tmp_path / "example.py").read_text() == "print('VECTOR')"


def test_unknown_tool_rejected(controller):
    with pytest.raises(PermissionError):
        controller.execute({
            "tool": "run_shell",
            "arguments": {},
        })


def test_invalid_arguments_rejected(controller):
    with pytest.raises(ValueError):
        controller.execute({
            "tool": "read_file",
            "arguments": {
                "path": "example.py",
                "extra": "not allowed",
            },
        })


def test_path_traversal_rejected(controller):
    with pytest.raises(PermissionError):
        controller.execute({
            "tool": "read_file",
            "arguments": {"path": "../../outside.txt"},
        })

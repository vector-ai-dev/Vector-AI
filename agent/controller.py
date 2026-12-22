import json

from agent.agent import VECTORAgent


class ToolController:
    MAX_ARGUMENT_SIZE = 1_000_000

    TOOL_SPECS = {
        "inspect_project": {
            "description": "List project files and inspect the workspace.",
            "arguments": {},
        },
        "read_file": {
            "description": "Read a text file from the workspace.",
            "arguments": {"path": "string"},
        },
        "search_files": {
            "description": "Search project files for text.",
            "arguments": {"query": "string"},
        },
        "write_file": {
            "description": "Write a file. Requires explicit user approval.",
            "arguments": {
                "path": "string",
                "content": "string",
            },
        },
    }

    def __init__(self, agent: VECTORAgent):
        self.agent = agent

    def get_tool_descriptions(self):
        return self.TOOL_SPECS

    def build_tool_prompt(self):
        return (
            "You are VECTOR, a coding assistant.\n"
            "When a tool is needed, respond with exactly one JSON object:\n"
            '{"tool":"tool_name","arguments":{}}\n'
            "Do not invent tools or arguments.\n"
            "Available tools:\n"
            + json.dumps(self.TOOL_SPECS, indent=2)
            + "\nWhen no tool is needed, respond normally."
        )

    def parse_call(self, raw):
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError("Invalid tool-call JSON.") from exc

        if not isinstance(raw, dict):
            raise ValueError("Tool call must be a JSON object.")

        if set(raw) != {"tool", "arguments"}:
            raise ValueError(
                "Tool call must contain exactly 'tool' and 'arguments'."
            )

        if not isinstance(raw["tool"], str):
            raise ValueError("Tool name must be a string.")

        if not isinstance(raw["arguments"], dict):
            raise ValueError("Tool arguments must be an object.")

        return raw["tool"], raw["arguments"]

    def execute(self, raw, approved=False):
        tool, arguments = self.parse_call(raw)

        if tool not in self.TOOL_SPECS:
            raise PermissionError(f"Unknown tool: {tool}")

        expected = set(self.TOOL_SPECS[tool]["arguments"])
        supplied = set(arguments)

        if supplied != expected:
            raise ValueError(
                f"Invalid arguments for {tool}. "
                f"Expected {sorted(expected)}."
            )

        for key, value in arguments.items():
            if not isinstance(value, str):
                raise TypeError(f"{key} must be a string.")

            if len(value.encode("utf-8")) > self.MAX_ARGUMENT_SIZE:
                raise ValueError(f"{key} is too large.")

        if tool == "inspect_project":
            result = self.agent.inspect_project()

        elif tool == "read_file":
            result = self.agent.read(arguments["path"])

        elif tool == "search_files":
            result = self.agent.search(arguments["query"])

        elif tool == "write_file":
            if not approved:
                return {
                    "status": "approval_required",
                    "tool": tool,
                    "arguments": {
                        "path": arguments["path"],
                        "content_length": len(
                            arguments["content"].encode("utf-8")
                        ),
                    },
                }

            result = self.agent.write(
                arguments["path"],
                arguments["content"],
            )

        else:
            raise PermissionError("Tool execution is not permitted.")

        self.agent.record_event(
            "tool_executed",
            {"tool": tool},
        )

        return {
            "status": "success",
            "tool": tool,
            "result": result,
        }

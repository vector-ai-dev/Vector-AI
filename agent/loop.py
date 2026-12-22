import json

from agent.controller import ToolController


class VECTORAgentLoop:
    def __init__(
        self,
        inference,
        controller: ToolController,
        max_tool_calls=5,
        enable_tools=False,
    ):
        self.inference = inference
        self.controller = controller
        self.max_tool_calls = max_tool_calls
        self.enable_tools = enable_tools

    def _system_prompt(self):
        return (
            "You are VECTOR, a programming and software engineering assistant.\n"
            "You may request tools using exactly this JSON format:\n"
            '{"tool":"tool_name","arguments":{}}\n'
            "Only request one tool at a time.\n"
            "Never invent tool names or arguments.\n"
            "After receiving a tool result, use it to decide what to do next.\n"
            "When finished, respond with normal text, not JSON.\n"
            "Available tools:\n"
            + json.dumps(
                self.controller.get_tool_descriptions(),
                indent=2,
            )
        )

    def _tool_request(self, response):
        try:
            data = json.loads(response)
        except (json.JSONDecodeError, TypeError):
            return None

        if isinstance(data, dict) and "tool" in data:
            return data

        return None

    def run(self, task, history=None):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("Task cannot be empty.")

        messages = [
            {
                "role": "system",
                "content": self._system_prompt(),
            }
        ]

        if history:
            for message in history:
                if message.get("role") in ("user", "assistant"):
                    messages.append({
                        "role": message["role"],
                        "content": message["content"],
                    })

        messages.append({
            "role": "user",
            "content": task,
        })

        tool_calls = []

        for _ in range(self.max_tool_calls + 1):
            response = self.inference.generate(messages)

            if not isinstance(response, str):
                raise TypeError("Model response must be text.")

            request = self._tool_request(response)

            if request is None:
                return {
                    "status": "completed",
                    "response": response,
                    "tool_calls": tool_calls,
                    "model_step": self.inference.step,
                }

            if not self.enable_tools:
                return {
                    "status": "tools_disabled",
                    "response": (
                        "VECTOR requested a tool, but tool execution "
                        "is currently disabled."
                    ),
                    "requested_tool": request,
                    "tool_calls": tool_calls,
                }

            if len(tool_calls) >= self.max_tool_calls:
                return {
                    "status": "tool_limit_reached",
                    "response": "VECTOR reached its tool-call limit.",
                    "tool_calls": tool_calls,
                }

            result = self.controller.execute(request)

            tool_calls.append({
                "request": request,
                "result": result,
            })

            messages.append({
                "role": "assistant",
                "content": response,
            })

            # A tool result is supplied as a new user-side observation.
            messages.append({
                "role": "user",
                "content": (
                    "Tool result:\n"
                    + json.dumps(result, ensure_ascii=False)
                    + "\nUse this result to continue the task."
                ),
            })

            if result.get("status") == "approval_required":
                return {
                    "status": "approval_required",
                    "response": (
                        "VECTOR wants to write a file. "
                        "Explicit approval is required."
                    ),
                    "tool_calls": tool_calls,
                }

        return {
            "status": "tool_limit_reached",
            "response": "VECTOR reached its tool-call limit.",
            "tool_calls": tool_calls,
        }


from dataclasses import dataclass, field
from typing import Any

from agent.agent import VECTORAgent


@dataclass
class WorkflowNode:
    id: str
    type: str
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class Workflow:
    id: str
    nodes: list[WorkflowNode]
    edges: list[tuple[str, str]]


class WorkflowEngine:
    ALLOWED_TYPES = {"trigger", "agent", "output"}

    def __init__(self, agent: VECTORAgent):
        self.agent = agent
        self.events = []

    def emit(self, event, node_id=None, details=None):
        record = {
            "event": event,
            "node_id": node_id,
            "details": details or {},
        }
        self.events.append(record)
        self.agent.record_event(event, record)

    def validate(self, workflow):
        nodes = {node.id: node for node in workflow.nodes}

        if len(nodes) != len(workflow.nodes):
            raise ValueError("Duplicate node IDs.")

        if not nodes:
            raise ValueError("Workflow is empty.")

        for node in workflow.nodes:
            if node.type not in self.ALLOWED_TYPES:
                raise ValueError(f"Unsupported node type: {node.type}")

        for source, target in workflow.edges:
            if source not in nodes or target not in nodes:
                raise ValueError("Connection references an unknown node.")

        starts = [n for n in workflow.nodes if n.type == "trigger"]

        if len(starts) != 1:
            raise ValueError("A workflow must have exactly one trigger.")

        return nodes, starts[0]

    def execute(self, workflow, task=""):
        self.events = []
        nodes, start = self.validate(workflow)

        outgoing = {}
        for source, target in workflow.edges:
            outgoing.setdefault(source, []).append(target)

        current = start.id
        visited = set()
        result = {"task": task}

        while current:
            if current in visited:
                raise ValueError("Workflow contains a cycle.")

            visited.add(current)
            node = nodes[current]

            self.emit("node_started", current)

            if node.type == "trigger":
                result["task"] = task

            elif node.type == "agent":
                action = node.config.get("action", "inspect_project")

                if action == "inspect_project":
                    result["data"] = self.agent.inspect_project()

                elif action == "search":
                    query = node.config.get("query", task)
                    if not query:
                        raise ValueError("Search requires a query.")
                    result["data"] = self.agent.search(query)

                else:
                    raise ValueError(f"Unsupported agent action: {action}")

            elif node.type == "output":
                self.emit("workflow_completed", current, result)
                return {
                    "status": "completed",
                    "result": result,
                    "events": self.events,
                }

            self.emit("node_completed", current)

            next_nodes = outgoing.get(current, [])

            if len(next_nodes) > 1:
                raise ValueError("Branching workflows are not supported yet.")

            current = next_nodes[0] if next_nodes else None

        raise ValueError("Workflow ended without an output node.")


from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from agent.workflow import (
    Workflow,
    WorkflowNode,
    WorkflowEngine,
)


class NodeInput(BaseModel):
    id: str
    type: str
    config: dict[str, Any] = Field(default_factory=dict)


class WorkflowInput(BaseModel):
    id: str
    nodes: list[NodeInput]
    edges: list[tuple[str, str]]
    task: str = ""


def create_workflow_router(agent):
    router = APIRouter()
    engine = WorkflowEngine(agent)

    @router.post("/api/workflow/execute")
    def execute_workflow(data: WorkflowInput):
        workflow = Workflow(
            id=data.id,
            nodes=[
                WorkflowNode(
                    id=node.id,
                    type=node.type,
                    config=node.config,
                )
                for node in data.nodes
            ],
            edges=data.edges,
        )

        try:
            return engine.execute(workflow, task=data.task)

        except (ValueError, PermissionError) as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            )

        except Exception:
            raise HTTPException(
                status_code=500,
                detail="Workflow execution failed.",
            )

    return router

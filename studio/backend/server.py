
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from studio.backend.workflow_api import create_workflow_router
from agent.agent import VECTORAgent

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT / "workspace"
FRONTEND = ROOT / "studio" / "frontend"

app = FastAPI(title="VECTOR Studio", version="1.0.0")

agent = VECTORAgent(WORKSPACE)
app.include_router(create_workflow_router(agent))


class FileRequest(BaseModel):
    path: str


class WriteRequest(BaseModel):
    path: str
    content: str


class SearchRequest(BaseModel):
    query: str


@app.get("/api/status")
def status():
    return {
        "name": "VECTOR",
        "status": "online",
        "engine": "not trained yet"
    }


@app.get("/api/project")
def project():
    return agent.inspect_project()


@app.post("/api/file/read")
def read_file(request: FileRequest):
    try:
        return {"content": agent.read(request.path)}
    except (ValueError, PermissionError, FileNotFoundError) as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.post("/api/file/write")
def write_file(request: WriteRequest):
    try:
        return {"result": agent.write(request.path, request.content)}
    except (ValueError, PermissionError, OSError) as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.post("/api/search")
def search(request: SearchRequest):
    return {"matches": agent.search(request.query)}


@app.get("/api/history")
def history():
    return {"events": agent.get_history()}


app.mount("/studio-assets", StaticFiles(directory=FRONTEND), name="studio-assets")


@app.get("/")
def studio():
    return FileResponse(FRONTEND / "index.html")

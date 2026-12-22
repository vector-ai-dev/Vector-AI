
from pathlib import Path

from agent.tools import ProjectTools
from agent.sandbox import Sandbox


class VECTORAgent:
    def __init__(self, workspace):
        self.workspace = Path(workspace).resolve()

        self.tools = ProjectTools(self.workspace)
        self.sandbox = Sandbox(self.workspace)

        self.history = []

    def inspect_project(self):
        files = self.tools.list_files()

        return {
            "workspace": str(self.workspace),
            "file_count": len(files),
            "files": files,
        }

    def read(self, path):
        return self.tools.read_file(path)

    def write(self, path, content):
        return self.tools.write_file(path, content)

    def search(self, query):
        return self.tools.search_files(query)

    def run_tests(self, *args):
        return self.sandbox.run("pytest", *args)

    def record_event(self, event, details=None):
        self.history.append({
            "event": event,
            "details": details or {},
        })

    def get_history(self):
        return self.history

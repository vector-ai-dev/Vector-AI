
import os
import subprocess
import tempfile
from pathlib import Path


class Sandbox:
    ALLOWED_COMMANDS = {
        "python": ["python", "-I"],
        "pytest": ["python", "-I", "-m", "pytest"],
    }

    def __init__(self, workspace, timeout=15):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout

    def run(self, command, *args):
        if command not in self.ALLOWED_COMMANDS:
            raise PermissionError("Command is not allowed.")

        if any(not isinstance(arg, str) for arg in args):
            raise TypeError("Command arguments must be strings.")

        executable = self.ALLOWED_COMMANDS[command]

        result = subprocess.run(
            executable + list(args),
            cwd=self.workspace,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            shell=False,
            env={
                "PATH": os.environ.get("PATH", ""),
                "PYTHONIOENCODING": "utf-8",
            },
        )

        return {
            "returncode": result.returncode,
            "stdout": result.stdout[-10000:],
            "stderr": result.stderr[-10000:],
        }

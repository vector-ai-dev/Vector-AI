
from pathlib import Path


class ProjectTools:
    def __init__(self, workspace="workspace"):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    def _resolve(self, path):
        target = (self.workspace / path).resolve()

        if not target.is_relative_to(self.workspace):
            raise PermissionError("Access outside workspace is forbidden.")

        return target

    def list_files(self):
        files = []

        for path in self.workspace.rglob("*"):
            if path.is_file():
                if any(part.startswith(".") for part in path.relative_to(self.workspace).parts):
                    continue

                files.append(str(path.relative_to(self.workspace)))

        return sorted(files)

    def read_file(self, path):
        target = self._resolve(path)

        if not target.is_file():
            raise FileNotFoundError(path)

        if target.stat().st_size > 1_000_000:
            raise ValueError("File is too large to read.")

        return target.read_text(encoding="utf-8")

    def write_file(self, path, content):
        target = self._resolve(path)

        if len(content.encode("utf-8")) > 1_000_000:
            raise ValueError("File is too large.")

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

        return {"success": True, "path": str(target.relative_to(self.workspace))}

    def search_files(self, query):
        if not query:
            raise ValueError("Search query cannot be empty.")

        matches = []

        for relative_path in self.list_files():
            try:
                content = self.read_file(relative_path)
            except (UnicodeDecodeError, ValueError):
                continue

            for line_number, line in enumerate(content.splitlines(), 1):
                if query.lower() in line.lower():
                    matches.append({
                        "file": relative_path,
                        "line": line_number,
                        "text": line.strip()[:500],
                    })

        return matches

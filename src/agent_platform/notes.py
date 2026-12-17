import os
import stat
from contextlib import ExitStack
from itertools import islice
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .agent import ToolCall

MAX_NOTE_BYTES = 8192
MAX_SCAN_ENTRIES = 500
MAX_SEARCH_HITS = 8


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=1, max_length=200)


class ReadArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    path: str = Field(min_length=1, max_length=512)


class NoteTools:
    def __init__(self, root: Path):
        self.root = root.resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("The notes root must be a directory")
        self.handlers = {
            "search_notes": (SearchArgs, self.search, "Search Markdown notes by text."),
            "read_note": (ReadArgs, self.read, "Read a Markdown note by relative path."),
        }

    def definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "name": name,
                "description": description,
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        field: {"type": "string"} for field in schema.model_fields
                    },
                    "required": list(schema.model_fields),
                    "additionalProperties": False,
                },
            }
            for name, (schema, _, description) in self.handlers.items()
        ]

    def execute(self, call: ToolCall) -> dict[str, Any]:
        tool = self.handlers.get(call.name)
        if tool is None:
            return {"error": "unknown_tool"}
        schema, handler, _ = tool
        try:
            args = schema.model_validate_json(call.arguments)
            return handler(**args.model_dump())
        except (ValidationError, ValueError):
            return {"error": "invalid_arguments"}
        except OSError:
            return {"error": "note_unavailable"}

    def read(self, path: str) -> dict[str, Any]:
        parts = path.split("/")
        if (
            any(part in ("", ".", "..") or part.startswith(".") for part in parts)
            or "\x00" in path
            or PurePosixPath(path).suffix.lower() != ".md"
        ):
            raise ValueError("Expected a relative Markdown path")

        # Walk by directory descriptor so replacing a path with a symlink
        # during traversal cannot redirect the read outside the notes root.
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        with ExitStack() as stack:
            directory = os.open(self.root, directory_flags)
            stack.callback(os.close, directory)
            for part in parts[:-1]:
                directory = os.open(part, directory_flags, dir_fd=directory)
                stack.callback(os.close, directory)
            note = os.open(
                parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
            )
            with os.fdopen(note, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("Expected a regular file")
                data = stream.read(MAX_NOTE_BYTES + 1)
        return {
            "path": path,
            "content": data[:MAX_NOTE_BYTES].decode("utf-8", errors="replace"),
            "truncated": len(data) > MAX_NOTE_BYTES,
        }

    def search(self, query: str) -> dict[str, Any]:
        term = query.strip().casefold()
        if not term:
            raise ValueError("Expected non-empty search text")
        hits = []
        for path in islice(self._entries(), MAX_SCAN_ENTRIES):
            if path.suffix.lower() != ".md":
                continue
            relative = path.relative_to(self.root).as_posix()
            if len(relative) > 512:
                continue
            try:
                content = self.read(relative)["content"].casefold()
                if term in relative.casefold() or term in content:
                    hits.append(relative)
            except (OSError, ValueError):
                continue
            if len(hits) == MAX_SEARCH_HITS:
                break
        return {"paths": hits}

    def _entries(self):
        for directory, subdirs, files in os.walk(self.root, followlinks=False):
            subdirs[:] = sorted(name for name in subdirs if not name.startswith("."))
            yield Path(directory)
            for name in sorted(files):
                if not name.startswith("."):
                    yield Path(directory, name)

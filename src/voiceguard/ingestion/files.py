"""Lazy readers that turn input files into raw record strings (one per conversation)."""

import json
from collections.abc import Iterator
from pathlib import Path


def iter_records(path: Path) -> Iterator[str]:
    """Yield raw records from .jsonl (streamed), .json (array / {"conversations": [...]})
    or .txt (the whole file is one transcript). A file that cannot be understood is
    yielded as a single raw record so it is rejected visibly instead of crashing the run.
    """
    suffix = path.suffix.lower()
    if suffix == ".json":
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            data = json.loads(text)
        except (ValueError, RecursionError):
            yield text
            return
        if isinstance(data, dict) and isinstance(data.get("conversations"), list):
            data = data["conversations"]
        if isinstance(data, list):
            for item in data:
                yield json.dumps(item, ensure_ascii=False)
        else:
            yield text
    elif suffix == ".txt":
        yield path.read_text(encoding="utf-8", errors="replace")
    else:  # .jsonl and anything else: one record per non-blank line, streamed
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.strip():
                    yield line.rstrip("\n")

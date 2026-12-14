"""Shared file output for the pipeline commands."""

import json
from pathlib import Path


def write_json(path: Path, records: object, *, source: Path, overwrite: bool) -> None:
    path = path.expanduser()
    source = source.expanduser()
    if path.exists() and source.samefile(path):
        raise ValueError("Input and output must be different files")
    payload = json.dumps(records, indent=2, ensure_ascii=False)
    with path.open("w" if overwrite else "x", encoding="utf-8") as output:
        output.write(payload + "\n")

"""User preferences. Never store credentials or conversation content here."""

import json
import os
from pathlib import Path
from uuid import uuid4


def home():
    return Path(os.getenv("PAPYRA_HOME", Path.home() / ".papyra")).expanduser()


def read(name, fallback):
    path = home() / name
    return json.loads(path.read_text()) if path.is_file() else fallback


def save(name, data):
    home().mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = home() / uuid4().hex
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(home() / name)


def recent():
    return [Path(p) for p in read("workspaces.json", []) if Path(p).is_dir()]


def remember(root):
    save("workspaces.json", [str(root)] + [str(p) for p in recent() if p != root][:19])

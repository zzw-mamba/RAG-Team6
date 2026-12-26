import hashlib
import json
import re
from pathlib import Path


def question_key(question):
    return re.sub(r"\s+", " ", question.casefold()).strip()


def question_hash(question):
    return hashlib.sha256(question_key(question).encode()).hexdigest()


def public_example(row):
    """Allowlist only inference-available fields, including inside contexts."""
    return {
        "id": row["id"],
        "question": row["question"],
        "ctxs": [
            {k: c[k] for k in ("id", "title", "text", "score") if k in c} for c in row["ctxs"]
        ],
    }


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()

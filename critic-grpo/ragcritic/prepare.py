"""Build a training-only search index and deterministic question-disjoint splits."""

import csv
import io
import json
import random
import sqlite3
import zipfile
from contextlib import closing, nullcontext
from pathlib import Path

from .data import public_example, question_hash, write_json


def add_sample(sample, row, count, size, rng):
    """Reservoir sampling in input order. The count includes the current row."""
    if count <= size:
        sample.append(row)
    else:
        slot = rng.randrange(count)
        if slot < size:
            sample[slot] = row


def draw(rows, size, seed, skip=0):
    rng = random.Random(seed)
    for _ in range(skip):
        rng.random()
    sample = []
    for count, row in enumerate(rows, 1):
        add_sample(sample, row, count, size, rng)
    return sample


def validation_splits(pool, dev):
    # Recover the fixed evaluation subset without relying on earlier experiment logs.
    # Two prior 256-question draws were excluded. Their samplers had consumed
    # one random number per training state (128 and 512 + 128 + 128, respectively).
    if len(pool) >= 512 + 3 * 256:
        keys = {r["id"] for r in dev}
        remaining = [r for r in pool if r["id"] not in keys]
        for seed, skip in [(20261017, 0), (20261018, 128)]:
            keys = {r["id"] for r in draw(remaining, 256, seed, skip)}
            remaining = [r for r in remaining if r["id"] not in keys]
        return dev[64:192], draw(remaining, 256, 20261019, 512 + 128 + 128)
    # Smaller custom datasets keep two disjoint subsets whenever possible.
    cut = min(128, len(dev) // 2)
    return dev[:cut], dev[cut : cut + 256]


def clean_training_row(raw, key):
    """Accept both retrieved ctxs and the original 2Wiki title/sentence pairs."""
    if "ctxs" not in raw:
        docs = []
        for title, sentences in raw["context"]:
            text = " ".join(sentences)
            doc_id = question_hash(title + "\n" + text)[:20]
            docs.append({"id": doc_id, "title": title, "text": text})
        raw = dict(raw, ctxs=docs, answers=[raw["answer"]])
    row = public_example(dict(raw, id="train-" + key[:20]))
    answers = raw["answers"]
    if (
        not isinstance(answers, list)
        or not answers
        or not all(isinstance(a, str) and a.strip() for a in answers)
    ):
        raise ValueError(f"Expected nonempty answer strings for {row['id']}")
    return dict(row, answers=answers)


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)


def prepare_test(archive, out):
    if archive is None or "test.json" not in archive.namelist():
        return set(), 0
    with archive.open("test.json") as stream:
        rows = [public_example(r) for r in json.load(stream)]
    ids = [str(r["id"]) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate test ID")
    if "sample_submission.csv" in archive.namelist():
        template = archive.read("sample_submission.csv")
        reader = csv.DictReader(io.StringIO(template.decode("utf-8-sig")))
        if reader.fieldnames != ["id", "answer"] or [r["id"] for r in reader] != ids:
            raise ValueError("Test IDs or columns differ from the submission template")
        (out / "sample_submission.csv").write_bytes(template)
    write_rows(out / "test.jsonl", rows)
    return {question_hash(r["question"]) for r in rows}, len(ids)


def prepare(source, output):
    import ijson

    source, out = Path(source), Path(output)
    out.mkdir(parents=True, exist_ok=False)
    rng, train_rng = random.Random(42), random.Random(20261016)
    pilot, train, dev, pool = [], [], [], []
    seen = set()
    ntrain = 0
    archive = zipfile.ZipFile(source) if source.suffix.lower() == ".zip" else nullcontext()
    with archive as z, closing(sqlite3.connect(out / "corpus.sqlite")) as db:
        test_keys, ntest = prepare_test(z, out)
        db.execute(
            "CREATE TABLE documents(id TEXT PRIMARY KEY,title TEXT NOT NULL,text TEXT NOT NULL)"
        )
        with z.open("train.json") if z else source.open("rb") as stream:
            for raw in ijson.items(stream, "item", use_float=True):
                key = question_hash(raw["question"])
                if key in test_keys or key in seen:
                    continue
                seen.add(key)
                row = clean_training_row(raw, key)
                if int(key[:16], 16) % 100 < 5:
                    pool.append(row)
                    add_sample(dev, row, len(pool), 512, rng)
                    continue
                ntrain += 1
                add_sample(pilot, row, ntrain, 64, rng)
                add_sample(train, row, ntrain, 2048, train_rng)
                db.executemany(
                    "INSERT OR IGNORE INTO documents VALUES (?,?,?)",
                    [(str(d["id"]), d.get("title", ""), d["text"]) for d in row["ctxs"]],
                )
                if ntrain % 10000 == 0:
                    db.commit()
                    print("Indexed training questions", ntrain, flush=True)
        if not ntrain:
            raise ValueError("No eligible training questions")
        db.commit()
        db.execute(
            "CREATE VIRTUAL TABLE passages USING fts5(id UNINDEXED,title,text,tokenize='unicode61 remove_diacritics 2')"
        )
        db.execute("INSERT INTO passages SELECT id,title,text FROM documents")
        count = db.execute("SELECT count(*) FROM documents").fetchone()[0]
        db.execute("DROP TABLE documents")
        db.commit()
        db.execute("VACUUM")
    rng.shuffle(dev)
    train_rng.shuffle(train)
    tune, confirmation = validation_splits(pool, dev)
    splits = {"pilot_train": pilot, "train": train, "tune": tune, "confirmation": confirmation}
    for name, rows in splits.items():
        write_rows(out / (name + ".jsonl"), rows)
    stats = dict(
        training_pool=ntrain,
        validation_pool=len(pool),
        passages=count,
        test=ntest,
        **{name: len(rows) for name, rows in splits.items()},
    )
    write_json(out / "counts.json", stats)
    return stats

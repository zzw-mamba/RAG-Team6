"""Small synthetic cases. No model, benchmark or network access required."""

import bz2
import json
import sqlite3
import zipfile
from types import SimpleNamespace

import pytest

from ragcritic import dbpedia_build
from ragcritic.data import file_hash, public_example, question_hash, read_jsonl
from ragcritic.dbpedia import OfflineEncyclopedia
from ragcritic.demo import Scripted, example
from ragcritic.evaluate import compare_batch, export, prepare_export, select, summarize
from ragcritic.guard import validate_audit
from ragcritic.metrics import critic_reward, trajectory_reward
from ragcritic.prepare import prepare
from ragcritic.protocol import parse_answer, parse_critique
from ragcritic.retrieval import Retriever
from ragcritic.train import align_decisions, pilot_group, training_rows


def test_data_isolation(tmp_path):
    row, _ = example()
    rows = [
        dict(
            row,
            question=f"Which place {i}?",
            answers=["hidden"],
            rationale="private",
            ctxs=[{"id": i, "title": "Town", "text": f"Town {i}", "has_answer": True}],
        )
        for i in range(200)
    ]
    test = dict(rows[0], id="001")
    z, out = tmp_path / "in.zip", tmp_path / "out"
    with zipfile.ZipFile(z, "w") as archive:
        archive.writestr("test.json", json.dumps([test]))
        archive.writestr("sample_submission.csv", "id,answer\n001,\n")
        archive.writestr("train.json", json.dumps(rows + rows))
    counts = prepare(z, out)
    assert counts["training_pool"] + counts["validation_pool"] == 199
    assert counts["test"] == 1 and counts["tune"] and counts["confirmation"]
    assert list(read_jsonl(out / "test.jsonl")) == [public_example(test)]
    train = training_rows(out, False, 42)
    assert all("has_answer" not in str(r) and "private" not in str(r) for r in train)
    with sqlite3.connect(out / "corpus.sqlite") as db:
        assert {r[0] for r in db.execute("SELECT text FROM passages")} == {
            r["ctxs"][0]["text"] for r in train
        }
    (out / "tune.jsonl").write_text(json.dumps(train[0]))
    with pytest.raises(ValueError, match="overlap"):
        training_rows(out, False, 42)


def test_public_2wiki_input(tmp_path):
    path = tmp_path / "train.json"
    q = next(str(i) for i in range(100) if int(question_hash(str(i))[:16], 16) % 100 >= 5)
    path.write_text(
        json.dumps(
            [{"question": q, "answer": "Town", "context": [["Test", ["A passage.", "Town."]]]}]
        )
    )
    prepare(path, tmp_path / "data")
    retriever = Retriever(corpus=tmp_path / "data" / "corpus.sqlite")
    assert retriever.retrieve("Town", [])[0]["text"] == "A passage. Town."


def test_local_facts(tmp_path, monkeypatch):
    base = "http://dbpedia.org/"
    raw = f"<{base}resource/Film> <{base}ontology/director> <{base}resource/Person> .\n"
    raw += f'<{base}resource/Person> <{base}ontology/birthDate> "1970-03-06" .\n'
    source = tmp_path / "fixture_lang=en.ttl.bz2"
    source.write_bytes(bz2.compress(raw.encode()))
    monkeypatch.setattr(dbpedia_build, "SOURCES", [("fixture", file_hash(source))])
    facts = OfflineEncyclopedia(dbpedia_build.build_snapshot(tmp_path))
    assert facts.related("Who is the director?", facts.fetch(["Film"])) == ["Person"]
    assert "6 March 1970" in facts.lookup("Person")["text"]
    assert facts.lookup("Missing") is None


def test_paired_answers_and_stopping():
    row, pipe = example()
    pair = dict(compare_batch(pipe, [row], "compare", {}))
    base, revised = pair["rag"][0], pair["critique"][0]
    assert not base["history"] and base["initial"] == revised["initial"] == base["final"]
    assert revised["final"]["answer"] == "Northport" and revised["stop_reason"] == "critic_stop"
    assert revised["revisions"] == 1
    assert summarize([dict(row, answers=["Northport"])], [revised])["corrected"] == 1
    assert "em" not in summarize([row], [revised])
    assert trajectory_reward(revised, ["Northport"])["total"] > 0
    assert trajectory_reward(revised, ["Eastbay"])["total"] < 0


def test_invalid_feedback_preserves_answer():
    row, pipe = example()
    pipe.critic = Scripted(
        {
            "action": "revise",
            "feedback": "Check",
            "evidence_ids": ["missing"],
            "suggested_answer": "",
        }
    )
    result = pipe.refine(pipe.initial([row]))[0]
    assert result["final"] == result["initial"] and result["stop_reason"] == "invalid_critique"


def test_pilot_reward_requires_real_revision():
    row, pipe = example()
    stop = {"action": "stop", "feedback": "OK", "suggested_answer": "", "evidence_ids": []}

    def generate(prompts, **kwargs):
        assert "unseen" not in str(prompts)

    reviews = [dict(stop, action="revise"), stop, stop, stop]
    sampler = SimpleNamespace(
        calls=[[{"text": json.dumps(c), "response": [1]} for c in reviews]], generate=generate
    )
    row.update(answers=["Northport", "unseen"], rationale="unseen")
    _, rewards = pilot_group(row, pipe.answer, Retriever(), sampler)
    assert rewards[0] > rewards[1] == rewards[2] == rewards[3]
    assert critic_reward("bad", "good", ["good"], parse_critique("broken", set())) == -1


def test_second_turn_credit_skips_stopped_branch():
    records = [
        {"history": [{"critic_raw": "stop"}]},
        {"history": [{"critic_raw": "revise"}, {"critic_raw": "done"}]},
    ]
    calls = [[{"text": "stop"}, {"text": "revise"}], [{"text": "done"}]]
    assert [i for i, _ in align_decisions(calls, records)] == [0, 1, 1]
    calls[1][0]["text"] = "mismatch"
    with pytest.raises(ValueError):
        align_decisions(calls, records)


def test_date_evidence_and_arithmetic():
    docs = [
        {"id": "A", "text": "Ada was born in 1920."},
        {"id": "B", "text": "Bea was born in 1940."},
    ]
    dates = [
        {
            "option": d["id"],
            "doc_id": d["id"],
            "quote": d["text"],
            "subject": d["text"][:3],
            "date": d["text"][-5:-1],
        }
        for d in docs
    ]
    audit = {
        "choice": "A",
        "change_type": "factual",
        "complete_chain": True,
        "a_status": "supported",
        "b_status": "contradicted",
        "option_dates": dates,
        "proofs": dates,
    }
    assert validate_audit(audit, docs, "A", "earlier")[0]
    assert not validate_audit(audit, docs, "A", "later")[0]
    dates[0]["quote"] = "Ada was born in 1900."
    assert not validate_audit(audit, docs, "A", "earlier")[0]


def test_selection_tiebreak():
    item = {"em": 0.5, "regressed": 1, "mean_revisions": 0.2}
    metrics = {"step-0008": item, "step-0004": item, "step-0012": dict(item, regressed=2)}
    assert select(metrics, metrics) == "step-0004"


def test_export_preserves_raw_and_requires_coverage(tmp_path):
    template = tmp_path / "template.csv"
    template.write_text("id,answer\n001,\n002,\n")
    invalid = {"id": "001", "final": parse_answer(r"""{"answer":"O\'Neil"}""")}
    prepare_export(invalid, Scripted())
    assert not invalid["final"]["valid"] and invalid["export_final"]["answer"] == "O'Neil"
    second = {"id": "002", "question": "Where?", "documents": [], "final": parse_answer("invalid")}
    prepare_export(second, Scripted({"answer": "Town"}))
    export(template, [second, invalid], tmp_path / "answers.csv")
    assert (tmp_path / "answers.csv").read_text() == "id,answer\n001,O'Neil\n002,Town\n"
    for group in (
        [second],
        [second, second],
        [invalid, {"id": "002", "final": parse_answer("bad")}],
    ):
        with pytest.raises(ValueError):
            export(template, group, tmp_path / "error.csv")


def test_reaching_limit_is_distinct_from_critic_stop():
    row, pipe = example()
    pipe.max_rounds = 1
    record = pipe.refine(pipe.initial([row]))[0]
    assert record["final"]["answer"] == "Northport"
    assert record["stop_reason"] == "max_revisions"

"""Candidate retrieval without answer labels; retains all 10 passages by default."""

import math
import re
from collections import Counter

STOP = {
    "date",
    "place",
    "birth",
    "death",
    "birthday",
    "nationality",
    "spouse",
    "husband",
    "wife",
    "older",
    "younger",
    "first",
    "last",
    "later",
    "same",
    "country",
    "both",
    "share",
    "movies",
    "directors",
    "composer",
    "actor",
    "singer",
    "cause",
    "out",
    "than",
    "got",
    "award",
    "located",
    "the",
    "a",
    "an",
    "of",
    "and",
    "or",
    "is",
    "are",
    "was",
    "were",
    "who",
    "what",
    "which",
    "when",
    "where",
    "did",
    "does",
    "do",
    "in",
    "on",
    "at",
    "to",
    "for",
    "by",
    "from",
    "film",
    "films",
    "movie",
    "director",
    "mother",
    "father",
    "born",
}


def tokens(text):
    return re.findall(r"\w+", text.casefold())


class Retriever:
    def __init__(self, top_k=10, reranker=None, device="cuda:0", corpus=None, query_model=None):
        self.top_k = top_k
        self.reranker_path, self.device = reranker, device
        self.model = self.tokenizer = None
        self.corpus, self.query_model, self.last_trace = bool(corpus), query_model, {}
        self.db = None
        if corpus:
            import sqlite3
            from pathlib import Path

            self.db = sqlite3.connect(Path(corpus).resolve().as_uri() + "?mode=ro", uri=True)

    def retrieve(self, question, contexts):
        if self.db is not None:
            from .protocol import evidence_text, json_object

            docs = self._merge(contexts, self._search(question))
            self.last_trace = {
                "corpus": self.corpus,
                "seed_count": len(docs),
                "queries": [question],
            }
            if self.query_model:
                seed = self._rank(question, docs)[:12]
                messages = [
                    {
                        "role": "system",
                        "content": 'You plan evidence retrieval for multi-hop factual questions. Given the question and potentially incomplete documents, identify missing intermediate entities or relationships. Return ONLY JSON: {"queries":["specific entity and relationship","next hop entity and relationship"]}. At most 3 short search queries. Use document facts or general knowledge; do not treat irrelevant passages as evidence. Do not answer the question.',
                    },
                    {
                        "role": "user",
                        "content": "Question: " + question + "\nDocuments:\n" + evidence_text(seed),
                    },
                ]
                raw = self.query_model.generate([messages], max_new_tokens=192)[0]
                parsed = json_object(raw["text"])
                queries = parsed.get("queries", []) if parsed else []
                queries = (
                    [q for q in queries[:3] if isinstance(q, str) and q.strip()]
                    if isinstance(queries, list)
                    else []
                )
                self.last_trace.update(expansion_raw=raw["text"], queries=[question] + queries)
                for query in queries:
                    docs = self._merge(docs, self._search(query))
            self.last_trace["candidate_count"] = len(docs)
            return self._diverse(self._rank(question, docs, self.last_trace["queries"][1:]))
        self.last_trace = {"queries": [question], "candidate_count": len(contexts)}
        return self._rank(question, contexts)[: self.top_k]

    @staticmethod
    def _merge(a, b):
        seen = set()
        result = []
        for d in list(a) + list(b):
            key = str(d["id"])
            if key not in seen:
                seen.add(key)
                result.append(d)
        return result

    def _search(self, query, limit=24):
        terms = list(
            dict.fromkeys(t for t in tokens(query) if t not in STOP and (len(t) > 1 or t.isdigit()))
        )[:18]
        if not terms:
            return []
        match = " OR ".join('"' + t.replace('"', "") + '"' for t in terms)
        conj = " AND ".join('"' + t.replace('"', "") + '"' for t in terms)
        sql = "SELECT id,title,text FROM passages WHERE passages MATCH ? ORDER BY bm25(passages,0,8,1) LIMIT ?"
        exact = self.db.execute(sql, (conj, 12)).fetchall()
        broad = self.db.execute(sql, (match, limit)).fetchall()
        return self._merge(
            [{"id": r[0], "title": r[1], "text": r[2]} for r in exact],
            [{"id": r[0], "title": r[1], "text": r[2]} for r in broad],
        )

    def _diverse(self, docs):
        counts = Counter()
        chosen = []
        for d in docs:
            title = d.get("title", "").casefold()
            if counts[title] < 2:
                chosen.append(d)
                counts[title] += 1
            if len(chosen) == self.top_k:
                break
        return chosen

    def _rank(self, question, contexts, extra_queries=None):
        # Source scores are uncalibrated; combine ranks rather than raw magnitudes.
        docs = [{k: c[k] for k in ("id", "title", "text", "score") if k in c} for c in contexts]
        q = [t for t in tokens(question) if t not in STOP]
        bags = [Counter(tokens(d.get("title", "") + " " + d["text"])) for d in docs]
        avg = sum(sum(b.values()) for b in bags) / max(len(bags), 1)
        bm = []
        for d, b in zip(docs, bags):
            score = 0.0
            for t in q:
                df = sum(t in other for other in bags)
                idf = math.log(1 + (len(bags) - df + 0.5) / (df + 0.5))
                tf = b[t]
                score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * sum(b.values()) / max(avg, 1)))
            title = set(tokens(d.get("title", ""))) - STOP
            score += 3 * len(title & set(q)) / max(len(title), 1)
            bm.append(score)
        rankings = [
            (1.0, sorted(range(len(docs)), key=lambda i: bm[i], reverse=True)),
            (
                0.25,
                sorted(
                    range(len(docs)), key=lambda i: float(docs[i].get("score", 0)), reverse=True
                ),
            ),
        ]
        if self.reranker_path:
            rankings.append((2.0, self._rerank(question, docs)))
            for query in extra_queries or []:
                rankings.append((1.5, self._rerank(query, docs)))
        fused = {
            i: sum(weight / (20 + rank.index(i) + 1) for weight, rank in rankings)
            for i in range(len(docs))
        }
        return [docs[i] for i in sorted(fused, key=fused.get, reverse=True)]

    def _rerank(self, question, docs):
        import torch

        if self.model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.reranker_path, local_files_only=True
            )
            self.model = (
                AutoModelForSequenceClassification.from_pretrained(
                    self.reranker_path, torch_dtype=torch.bfloat16, local_files_only=True
                )
                .to(self.device)
                .requires_grad_(False)
                .eval()
            )
        pairs = [(question, d.get("title", "") + "\n" + d["text"]) for d in docs]
        scores = []
        with torch.inference_mode():
            for start in range(0, len(pairs), 16):
                batch = self.tokenizer(
                    pairs[start : start + 16],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                scores.extend(self.model(**batch).logits.reshape(-1).float().cpu().tolist())
        return sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)

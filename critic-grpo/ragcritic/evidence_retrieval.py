"""Two-stage, entity-anchored retrieval with explicit per-hop evidence retention."""

import json

from .protocol import evidence_text, json_object
from .retrieval import STOP, Retriever, tokens


def string_list(text, key, limit):
    obj = json_object(text)
    value = obj.get(key, []) if obj else []
    if not obj:
        decoder = json.JSONDecoder()
        for i, c in enumerate(text):
            if c == "[":
                try:
                    value, _ = decoder.raw_decode(text[i:])
                    break
                except ValueError:
                    pass
    return (
        [v.strip()[:180] for v in value[:limit] if isinstance(v, str) and v.strip()]
        if isinstance(value, list)
        else []
    )


class EvidenceRetriever(Retriever):
    def __init__(self, *args, top_k=14, encyclopedia=None, **kwargs):
        super().__init__(*args, top_k=top_k, **kwargs)
        self.search_cache = {}
        from .dbpedia import OfflineEncyclopedia

        self.encyclopedia = OfflineEncyclopedia(encyclopedia) if encyclopedia else None

    def _search(self, query, limit=32):
        key = (query, limit)
        if key not in self.search_cache:
            self.search_cache[key] = self._search_uncached(query, limit)
        return self.search_cache[key]

    def _search_uncached(self, query, limit=32):
        if self.db is None:
            return []
        terms = tokens(query)
        phrases = []
        # Title field phrases preserve names such as '7 Women', which broad OR loses.
        for width in range(min(6, len(terms)), 1, -1):
            for start in range(len(terms) - width + 1):
                part = terms[start : start + width]
                if part[0] in STOP or part[-1] in STOP:
                    continue
                phrases.append(" ".join(part))
        title_rows = []
        for phrase in list(dict.fromkeys(phrases))[:24]:
            rows = self.db.execute(
                "SELECT id,title,text FROM passages WHERE passages MATCH ? ORDER BY bm25(passages,0,8,1) LIMIT 5",
                ('title:"' + phrase + '"',),
            ).fetchall()
            title_rows.extend({"id": r[0], "title": r[1], "text": r[2]} for r in rows)
        return self._merge(title_rows, super()._search(query, limit))

    def _select(self, question, docs, queries):
        ranked = self._rank(question, docs)
        # Interleave query-specific evidence instead of fusing away a missing hop.
        lanes = [ranked[:5]]
        for query in queries:
            pool = self._search(query)
            if pool:
                ids = {str(v["id"]) for v in pool}
                pool = self._merge([d for d in docs if str(d["id"]) in ids], pool)
                lanes.append(self._rank(query, pool)[:3])
        chosen = []
        for depth in range(5):
            for lane in lanes:
                if depth < len(lane):
                    chosen = self._merge(chosen, [lane[depth]])
        chosen = self._merge(chosen, ranked)
        chosen = self._diverse(chosen)
        return self._budget(chosen)

    def _budget(self, chosen):
        tokenizer = getattr(self.query_model, "tokenizer", None)
        budget = getattr(self.query_model, "max_input", 7168) - 1900
        kept = []
        used = 0
        excluded = []
        for d in chosen:
            text = evidence_text([d])
            size = (
                len(tokenizer.encode(text, add_special_tokens=False))
                if tokenizer
                else len(text) // 3 + 1
            )
            if used + size <= budget:
                kept.append(d)
                used += size
            else:
                excluded.append(str(d["id"]))
        self.last_trace.update(document_token_estimate=used, budget_excluded_ids=excluded)
        return kept

    def retrieve(self, question, contexts):
        self.search_cache = {}
        clean = [{k: c[k] for k in ("id", "title", "text", "score") if k in c} for c in contexts]
        docs = self._merge(clean, self._search(question))
        self.last_trace = {
            "policy": "evidence_v2",
            "corpus": self.corpus,
            "queries": [question],
            "expansions": [],
            "seed_count": len(docs),
        }
        encyclopedia_docs = []
        if self.encyclopedia and self.query_model:
            self.encyclopedia.events = []
            messages = [
                {
                    "role": "system",
                    "content": 'Extract only the explicitly named people, films, places or works from the question. Return ONLY JSON: {"entities":["exact Wikipedia-style article title"]}. At most 3 titles, preserving disambiguation years. Convert (1976 Film) to (1976 film). Do not infer unnamed directors, relatives, composers or answers. For example a question about the composer of 7 Women gives ["7 Women"].',
                },
                {"role": "user", "content": question},
            ]
            raw = self.query_model.generate([messages], max_new_tokens=128)[0]
            names = string_list(raw["text"], "entities", 3)
            encyclopedia_docs = self.encyclopedia.fetch(names[:3])
            for _ in range(2):
                names = self.encyclopedia.related(question, encyclopedia_docs)
                known = {d["title"] for d in encyclopedia_docs}
                extra = self.encyclopedia.fetch([n for n in names if n not in known])
                encyclopedia_docs = self._merge(encyclopedia_docs, extra)
            docs = self._merge(encyclopedia_docs, docs)
            self.last_trace["entity_extraction_raw"] = raw["text"]
        queries = []
        if self.query_model:
            for hop in range(2):
                seed = self._select(question, docs, queries)[0:12]
                prompt = [
                    {
                        "role": "system",
                        "content": 'Plan searches for a multi-hop factual question. First identify the exact named work/person and year from the question. Then follow the requested role (composer is not director), and retrieve the next entity and requested property. Ignore similar titles with different years. Use specific entity names, not a whole question containing several entities. Search separately for each comparison branch. Return ONLY JSON: {"queries":["exact work title and year director/composer", "intermediate person birth/death/spouse"]}. At most 3 SHORT queries. On the second pass, use newly retrieved facts to search the NEXT relation. Do not produce the final answer. Avoid repeating existing searches.',
                    },
                    {
                        "role": "user",
                        "content": f"Question: {question}\nPrevious searches: {queries}\nDocuments:\n{evidence_text(seed)}",
                    },
                ]
                raw = self.query_model.generate([prompt], max_new_tokens=192)[0]
                proposed = string_list(raw["text"], "queries", 3)
                fresh = [
                    q.strip()[:180]
                    for q in proposed[:3]
                    if isinstance(q, str) and q.strip() and q.strip() not in queries
                ]
                self.last_trace["expansions"].append(
                    {"hop": hop + 1, "raw": raw["text"], "queries": fresh}
                )
                for query in fresh:
                    docs = self._merge(docs, self._search(query))
                queries.extend(fresh)
                if not fresh:
                    break
        self.last_trace.update(queries=[question] + queries, candidate_count=len(docs))
        if self.encyclopedia:
            self.last_trace["encyclopedia_sources"] = list(self.encyclopedia.events)
        # Keep compact facts for explicit entities AND their requested intermediate relations.
        # Their content and sources remain in the same budget as retrieved passages.
        ranked = self._select(question, docs, queries)
        if encyclopedia_docs:
            relevant = self._rank(question, encyclopedia_docs)[:6]
            ranked = self._budget(self._merge(relevant, ranked)[: self.top_k])
        return ranked

    def refresh(self, question, docs, critique):
        queries = critique.get("search_queries", [])
        if not isinstance(queries, list):
            queries = []
        queries = [q.strip()[:180] for q in queries[:2] if isinstance(q, str) and q.strip()]
        names = critique.get("search_entities", [])
        if not isinstance(names, list):
            names = []
        if not queries and not names:
            return docs, {"queries": [], "added_ids": []}
        expanded = list(docs)
        for q in queries:
            expanded = self._merge(expanded, self._search(q))
        # Only use entity names from the critique.
        facts = []
        if self.encyclopedia:
            self.encyclopedia.events = []
            facts = self.encyclopedia.fetch(names[:2])
            facts = self._merge(
                facts, self.encyclopedia.fetch(self.encyclopedia.related(question, facts))
            )
            expanded = self._merge(facts, expanded)
        final = self._select(question, expanded, queries)
        if facts:
            final = self._budget(self._merge(facts, final)[: self.top_k])

        old = {str(d["id"]) for d in docs}
        return final, {
            "queries": queries,
            "search_entities": names,
            "added_ids": [str(d["id"]) for d in final if str(d["id"]) not in old],
            "encyclopedia_sources": list(self.encyclopedia.events) if self.encyclopedia else [],
        }

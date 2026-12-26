"""Read-only DBpedia facts from a complete, pinned local snapshot; no HTTP path."""

import datetime
import hashlib
import json
import re
import sqlite3
import unicodedata
from contextlib import closing
from pathlib import Path
from urllib.parse import unquote

PROPERTIES = {
    "birthDate",
    "deathDate",
    "birthPlace",
    "deathPlace",
    "spouse",
    "father",
    "mother",
    "parent",
    "director",
    "musicComposer",
    "music",
    "composer",
    "country",
    "nationality",
    "citizenship",
    "award",
    "awards",
    "author",
    "writer",
    "producer",
    "starring",
    "releaseDate",
    "wikiPageRedirects",
    "abstract",
    "comment",
}
RELATIONS = {
    "director": ["director"],
    "composer": ["musicComposer", "music", "composer"],
    "spouse": ["spouse"],
    "husband": ["spouse"],
    "wife": ["spouse"],
    "father": ["father", "parent"],
    "mother": ["mother", "parent"],
}


class OfflineEncyclopedia:
    """Read the selected English DBpedia properties from a local SQLite index."""

    def __init__(self, database):
        self.path = Path(database).resolve()
        self.events = []
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            meta = {k: json.loads(v) for k, v in db.execute("SELECT key,value FROM metadata")}
        if (
            meta.get("complete") is not True
            or meta.get("language") != "en"
            or meta.get("version") != "2022.12.01"
            or meta.get("properties") != sorted(PROPERTIES)
        ):
            raise ValueError("Incomplete or incompatible DBpedia index")
        self.snapshot = meta["version"]

    def _record(self, title, status):
        self.events.append({"title": title, "status": status, "snapshot": self.snapshot})

    def fetch(self, titles):
        names = list(dict.fromkeys(t for t in titles if isinstance(t, str)))[:6]
        return [doc for name in names if (doc := self.lookup(name))]

    def related(self, question, docs):
        wanted = {
            prop
            for word, props in RELATIONS.items()
            if word in question.casefold()
            for prop in props
        }
        wanted.add("wikiPageRedirects")
        names = []
        for d in docs:
            for relation in sorted(wanted):
                names.extend(d.get("links", {}).get(relation, []))
        return list(dict.fromkeys(names))[:6]

    def _rows(self, title):
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            return db.execute(
                "SELECT predicate,kind,value,language,datatype FROM facts WHERE subject=? "
                "ORDER BY predicate,kind,value,language,datatype",
                (title,),
            ).fetchall()

    def lookup(self, title, allow_variant=True):
        title = unicodedata.normalize("NFC", title.strip()).replace(" ", "_")
        title = title.replace("(Film)", "(film)").replace("_Film)", "_film)")
        if not title or len(title) > 160 or "://" in title:
            return None
        rows = self._rows(title)
        canonical = title
        redirects = []
        visited = {title}
        # Resolve redirects within the same immutable snapshot, with an explicit cycle bound.
        for _ in range(8):
            targets = [
                unquote(v.removeprefix("http://dbpedia.org/resource/"))
                for p, k, v, lang, datatype in rows
                if p == "http://dbpedia.org/ontology/wikiPageRedirects" and k == "uri"
            ]
            if not targets:
                break
            target = targets[0]
            if target in visited:
                self._record(title, "redirect_cycle")
                return None
            visited.add(target)
            redirects.append(target.replace("_", " "))
            canonical = target
            rows = self._rows(target)
        else:
            self._record(title, "redirect_limit")
            return None
        if not rows:
            self._record(title, "no_retained_facts")
            if allow_variant:
                alternate = "_".join(
                    w.lower()
                    if i and w.casefold() in {"of", "in", "and", "the", "de", "du", "la", "le"}
                    else w
                    for i, w in enumerate(title.split("_"))
                )
                if alternate != title:
                    return self.lookup(alternate, allow_variant=False)
            return None
        digest = hashlib.sha256(title.encode()).hexdigest()
        facts, links = [], {}
        properties = {p for p, *_ in rows}
        counts = {}
        ordered = sorted(set(rows), key=lambda r: ("dbpedia.org/ontology/" not in r[0], r))
        for predicate, kind, value, language, datatype in ordered:
            prop = predicate.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
            if prop not in PROPERTIES:
                continue
            if (
                "/ontology/" not in predicate
                and "http://dbpedia.org/ontology/" + prop in properties
            ):
                continue
            counts[predicate] = counts.get(predicate, 0) + 1
            if counts[predicate] > 12:
                continue
            value = value.strip()
            if not value:
                continue
            if kind == "uri":
                if not value.startswith("http://dbpedia.org/resource/"):
                    continue
                value = unquote(value[len("http://dbpedia.org/resource/") :]).replace("_", " ")
                links.setdefault(prop, []).append(value)
            if prop in ("abstract", "comment"):
                value = value[:1600]
            if re.fullmatch(r"\d{4}-\d\d-\d\d", value):
                try:
                    date = datetime.date.fromisoformat(value)
                    value += f" ({date.day} {date.strftime('%B %Y')}; {date.strftime('%B')} {date.day}, {date.year})"
                except ValueError:
                    pass
            facts.append(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", prop) + ": " + value)
        if redirects:
            links["wikiPageRedirects"] = redirects
        facts = list(dict.fromkeys(facts))[:60]
        if not facts:
            self._record(title, "no_usable_facts")
            return None
        self._record(title, "hit")
        return {
            "id": "dbpedia-" + digest[:20],
            "title": title.replace("_", " "),
            "text": "Public encyclopedia facts about "
            + title.replace("_", " ")
            + ".\n"
            + "\n".join(facts),
            "links": links,
            "snapshot": self.snapshot,
            "canonical_title": canonical.replace("_", " "),
        }

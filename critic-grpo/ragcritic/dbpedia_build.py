"""Stream pinned DBpedia N-Triples-compatible Turtle dumps into a local projection."""

import bz2
import json
import re
import shutil
import sqlite3
import unicodedata
from pathlib import Path
from urllib.parse import unquote
from urllib.request import urlopen

from .data import file_hash
from .dbpedia import PROPERTIES

RESOURCE = "http://dbpedia.org/resource/"
HEAD = re.compile(r"^<([^<>]*)>\s+<([^<>]*)>\s+(.*?)\s+\.\s*$")
LITERAL = re.compile(r'^"((?:[^"\\]|\\.)*)"(?:@([a-zA-Z0-9-]+)|\^\^<([^<>]*)>)?$')
ESCAPE = re.compile(r'\\(U[0-9a-fA-F]{8}|u[0-9a-fA-F]{4}|[tbnrf"\'\\])')
ESCAPES = {"t": "\t", "b": "\b", "n": "\n", "r": "\r", "f": "\f", '"': '"', "'": "'", "\\": "\\"}


def rdf_unescape(value):
    """Decode RDF escapes without corrupting UTF-8 or interpreting unknown escapes."""

    def decode(match):
        token = match.group(1)
        return chr(int(token[1:], 16)) if token[0] in ("u", "U") else ESCAPES[token]

    # An escape must be one of the RDF escape forms. Doubled backslashes are consumed once.
    result = []
    position = 0
    for match in ESCAPE.finditer(value):
        preceding = value[position : match.start()]
        if "\\" in preceding:
            raise ValueError("Unsupported RDF escape")
        result.extend((preceding, decode(match)))
        position = match.end()
    if "\\" in value[position:]:
        raise ValueError("Unsupported trailing RDF escape")
    result.append(value[position:])
    return "".join(result)


def title_from_uri(uri):
    uri = rdf_unescape(uri)
    if not uri.startswith(RESOURCE):
        return None
    return unicodedata.normalize("NFC", unquote(uri[len(RESOURCE) :]))


def parse_line(line):
    """Parse the one-expanded-triple-per-line syntax of the pinned official files.

    Reject unexpected selected syntax rather than silently dropping relevant evidence.
    Unused predicates and non-English values are deliberately outside the projection.
    """
    if not line.strip() or line.startswith("#"):
        return None
    # Split just the two leading IRIs first; most infobox predicates are unused.
    fields = line.split("> ", 2)
    if len(fields) != 3:
        raise ValueError("Unexpected official dump syntax: " + line[:120])
    predicate = fields[1].lstrip("<")
    prop = predicate.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
    if prop not in PROPERTIES:
        return None
    if not (
        predicate.startswith(("http://dbpedia.org/ontology/", "http://dbpedia.org/property/"))
        or predicate == "http://www.w3.org/2000/01/rdf-schema#comment"
    ):
        return None
    match = HEAD.fullmatch(line.rstrip("\n"))
    if not match:
        raise ValueError("Unsupported relevant triple: " + line[:120])
    subject, predicate, obj = match.groups()
    title = title_from_uri(subject)
    if title is None:
        return None
    if obj.startswith("<") and obj.endswith(">"):
        value = rdf_unescape(obj[1:-1])
        if not value.startswith(RESOURCE):
            return None
        return title, predicate, "uri", value, "", ""
    literal = LITERAL.fullmatch(obj)
    if not literal:
        raise ValueError("Unsupported relevant literal: " + line[:120])
    value, language, datatype = literal.groups()
    language = language or ""
    if language and language.lower() != "en":
        return None
    return title, predicate, "literal", rdf_unescape(value), language, datatype or ""


CREATE = """CREATE TABLE facts(subject TEXT NOT NULL, predicate TEXT NOT NULL,
            kind TEXT NOT NULL, value TEXT NOT NULL, language TEXT NOT NULL,
            datatype TEXT NOT NULL)"""


# DBpedia Databus English release. See README for attribution and licenses.
VERSION = "2022.12.01"
SOURCES = [
    (
        "mappings/mappingbased-literals",
        "094b566bc9983842b1e97cecb2119c0e0f640e0a13882cf3f294b91b02ab770a",
    ),
    (
        "mappings/mappingbased-objects",
        "76747563b7bb6587d8707ae65489186b54d17acec060da7566397992c171371a",
    ),
    (
        "generic/infobox-properties",
        "6bd89440afb3f70bed03278170e68899cad40875b7ffd86261b616196beee9fe",
    ),
    ("generic/redirects", "0dbdbcd3b251afe0f9b0a46092684881819e859cca9275db63dd065307dc518a"),
    ("text/short-abstracts", "e4793027fabd922948763794c4643b07729d207bb537fc766a15961aa711efdd"),
]


def download(folder, artifact, digest):
    filename = artifact.split("/")[-1] + "_lang=en.ttl.bz2"
    path = folder / filename
    if not path.exists():
        url = f"https://downloads.dbpedia.org/repo/dbpedia/{artifact}/{VERSION}/{filename}"
        tmp = path.with_suffix(".partial")
        print("Downloading", filename, flush=True)
        with urlopen(url, timeout=120) as response, tmp.open("wb") as output:
            shutil.copyfileobj(response, output)
        if file_hash(tmp) != digest:
            raise ValueError(f"Corrupt download for {filename}")
        tmp.rename(path)
    elif file_hash(path) != digest:
        raise ValueError(f"Unexpected contents of {path}")
    return path


def build_snapshot(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "facts.sqlite"
    tmp = folder / "facts.partial.sqlite"
    if target.exists() or tmp.exists():
        raise FileExistsError("Choose a fresh DBpedia directory or inspect the existing build")
    sources = [download(folder, *item) for item in SOURCES]
    db = sqlite3.connect(tmp)
    try:
        db.execute(CREATE)
        for source in sources:
            print("Indexing", source.name, flush=True)
            with bz2.open(source, "rt", encoding="utf-8") as stream:
                db.executemany(
                    "INSERT INTO facts VALUES (?,?,?,?,?,?)",
                    (row for line in stream if (row := parse_line(line)) is not None),
                )
            db.commit()
        db.execute("CREATE INDEX by_subject ON facts(subject)")
        db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        meta = {
            "version": VERSION,
            "language": "en",
            "properties": sorted(PROPERTIES),
            "complete": True,
        }
        db.executemany(
            "INSERT INTO metadata VALUES (?,?)", [(k, json.dumps(v)) for k, v in meta.items()]
        )
        db.commit()
    finally:
        db.close()
    tmp.rename(target)
    return str(target)

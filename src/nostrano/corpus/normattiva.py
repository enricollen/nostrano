"""Parse Normattiva JSON collections (in-force text) into documents made of articles.

A document is one act; its units are the articles, each with number, heading
(rubrica) and cleaned text. Repealed acts and repealed articles are dropped.
"""

from __future__ import annotations

import json
import logging
import re
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from nostrano.corpus.text import fix_legacy_accents

log = logging.getLogger(__name__)

ELI_BASE = "https://www.normattiva.it/"

_REPEALED_ARTICLE = re.compile(r"\(\(\s*ARTICOLO\s+(ABROGATO|SOPPRESSO)", re.IGNORECASE)
_UPDATE_NOTE = re.compile(r"-{5,}.*", re.DOTALL)  # "-------- AGGIORNAMENTO (n)" notes at the end
# The article header line ("Art. 2.", "Art. 3-bis", "Articolo unico"). Whatever precedes it is
# the enacting formula of the act, whatever its wording.
_ARTICLE_LINE = re.compile(
    r"^(Art\.?\s*\d+[\w-]*\.?(\s+(bis|ter|quater|quinquies|sexies|septies|octies))?\.?|Articolo unico\.?)$",
    re.IGNORECASE)
_HEADING_LINE = re.compile(r"^\(.*\)\.?$")
# Enacting formula with no article header after it: cut after its last line.
_ENACTING_START = re.compile(
    r"^(IL PRESIDENTE|LA CAMERA DEI DEPUTATI|IL CAPO PROVVISORIO|IL MINISTRO|IL CONSIGLIO|VITTORIO EMANUELE|UMBERTO)",
    re.IGNORECASE)
_ENACTING_END = re.compile(r"(PROMULGA|EMANA|E M A N A|DECRETA|ADOTTA|decretiamo|ordiniamo|:)\s*$", re.IGNORECASE)
# Closing formula: seal, place and date, signatures of officials, registration. Dropped with all that follows.
_CLOSING_LINE = re.compile(
    r"(munit[oa] d\w* sigillo,? d\w* Stato|^Dat[oa] a \w+,? add[iì]|^Visto, il Guardasigilli|"
    r"^Registrat[oa] alla Corte dei conti|^Roma,? \d|^Roma,? add[iì])", re.IGNORECASE)


@dataclass
class Article:
    number: str
    heading: str
    text: str


@dataclass
class Act:
    doc_id: str
    title: str
    act_type: str
    date: str
    number: str
    urn: str
    url: str
    vigenza: str  # date of the in-force version
    articles: list[Article] = field(default_factory=list)


def _same_text(a: str, b: str) -> bool:
    def norm(x: str) -> str:
        return re.sub(r"\W+", " ", x).strip().lower()
    return norm(a) == norm(b)


def _drop_enacting_formula(lines: list[str]) -> list[str]:
    header = next((i for i, line in enumerate(lines) if _ARTICLE_LINE.match(line)), None)
    if header is not None:
        return lines[header + 1:]
    if lines and _ENACTING_START.match(lines[0]):
        ends = [i for i, line in enumerate(lines[:60]) if _ENACTING_END.search(line)]
        if ends:
            return lines[ends[-1] + 1:]
    return lines


def _drop_closing_formula(lines: list[str]) -> list[str]:
    closing = next((i for i, line in enumerate(lines) if _CLOSING_LINE.search(line)), None)
    return lines if closing is None else lines[:closing]


def clean_article_text(text: str, heading: str = "") -> str:
    """Remove editorial markup, enacting and closing formulas; keep the normative text."""
    text = _UPDATE_NOTE.sub("", text)
    text = text.replace("((", "").replace("))", "")  # markers of amended text
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    lines = _drop_closing_formula(_drop_enacting_formula([line for line in lines if line]))
    while lines and (_HEADING_LINE.match(lines[0]) or (heading and _same_text(lines[0], heading))):
        lines.pop(0)
    return "\n".join(lines)


def _iter_articles(node: dict) -> Iterator[dict]:
    if node.get("nomeNir") == "articolo" and node.get("testo"):
        yield node
    for child in node.get("elementi") or []:
        yield from _iter_articles(child)


def _vigenza_from_name(name: str) -> str:
    match = re.search(r"VIGENZA_(\d{4}-\d{2}-\d{2})", name)
    return match.group(1) if match else ""


def parse_act(raw: dict, file_name: str) -> Act | None:
    meta = raw["metadati"]
    if meta.get("abrogato") == "si":
        return None
    title = re.sub(r"\s+", " ", raw["intestazione"].get("titoloDoc") or meta.get("titoloDoc") or "").strip()
    title = re.sub(r"\s*\(\w{5,}\)\s*$", "", title.replace("((", "").replace("))", ""))  # trailing "(16G00062)"
    act = Act(
        doc_id=f"normattiva:{meta['redazione']}",
        title=fix_legacy_accents(f"{meta['tipoDoc'].capitalize()} {meta['dataDoc']}, n. {meta['numDoc']} - {title}"),
        act_type=meta["tipoDoc"],
        date=meta["dataDoc"],
        number=meta["numDoc"],
        urn=meta["urn"],
        url=ELI_BASE + meta["eli"],
        vigenza=_vigenza_from_name(file_name),
    )
    for node in _iter_articles(raw["articolato"]):
        if _REPEALED_ARTICLE.search(node["testo"]):
            continue
        heading = fix_legacy_accents((node.get("rubricaNir") or "").strip())
        text = fix_legacy_accents(clean_article_text(node["testo"], heading))
        if text:
            act.articles.append(Article(node.get("numNir") or node.get("idNir") or "", heading, text))
    return act if act.articles else None


def iter_acts(zip_path: Path) -> Iterator[Act]:
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if not name.endswith(".json"):
                continue
            try:
                raw = json.loads(archive.read(name))
            except json.JSONDecodeError:
                log.warning("JSON non valido, saltato: %s/%s", zip_path.name, name)
                continue
            act = parse_act(raw, name)
            if act:
                yield act

"""Procedural speech rules for the five chambers, and `classify(text, source)`.

An utterance is the row's spoken words: the US speaker prefix, the Italian role or name and the stage directions are
cut off first and kept as evidence. The spoken words are normalized (NFKC, casefold, one space). A lead rule decides a
row that opens on an unambiguous chair formula; otherwise the row is read as a chain of pieces, each fully matching one
rule of its chamber, pieces split by punctuation. Fillers (a vocative, a thank-you) and candidate pieces sit in the
chain without deciding it. The chain's category is its strongest confirmed piece (chair_procedural, then
formula_opinion, then reaction); a chain with no confirmed piece only raises `candidate`; one piece left unmatched
makes the utterance substantive. The rule tables (id, kind, scope, pattern) are in ruleset.py.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import NamedTuple

try:
    from ruleset import LEADS, RULES, SCOPES
except ImportError:  # imported as a package module
    from .ruleset import LEADS, RULES, SCOPES

CATEGORIES = ("chair_procedural", "formula_opinion", "reaction", "substantive", "placeholder")
# A chain takes its strongest piece; an item reference (« Emendamento 6.150 Lucchini ») is the chair's alone,
# and yields to a rapporteur's or government's opinion in the same turn.
RANK = {"chair": 0, "formula": 1, "item": 1.5, "reaction": 2}
NAMES = {"chair": "chair_procedural", "formula": "formula_opinion", "item": "chair_procedural", "reaction": "reaction"}

US_MEMBER = (r"(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+(?:[A-Z][A-Za-z'\-]*\.?\s+){0,4}?(?:Mc|Mac|De|Di|Du|La|Le|O')?[A-Z][A-Z'\-]+"
             r"(?:\s+of\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)?")
US_PRESIDING = (r"The\s+(?:SPEAKER|PRESIDING\s+OFFICER|CHAIR(?:MAN|WOMAN)?|ACTING\s+(?:CHAIR(?:MAN|WOMAN)?|SPEAKER|PRESIDENT)"
                r"|VICE\s+PRESIDENT|PRESIDENT|CLERK)(?:\s+pro\s+tempore)?")
US_PREFIX = re.compile(rf"^\s*(?P<prefix>(?P<presiding>{US_PRESIDING})|{US_MEMBER})\.\s*")
# Italian rows open on the speaker's role (« Relatore di minoranza. », « Sottosegretario di Stato per la salute. »).
IT_ROLE = re.compile(r"^\s*(?:\.\s*)?(?P<prefix>(?:[A-ZÀ-Ý][A-ZÀ-Ý'\- ]{2,60},\s*,?\s*)?(?:[A-ZÀ-Ý][\w'\-]*,{0,2}\s+){0,4}?(?:[Rr]elat(?:ore|rice)|[Ss]ottosegretari[oa]"
                     r"|[Mm]inistr[oa]|[Vv]ice ?[Mm]inistr[oa]|(?:[Vv]ice)?[Pp]resident[ea] della [IVXL]+ [Cc]ommissione|[Qq]uestore"
                     r"|[Ss]egretari[oa])(?:\s+f\.\s?f\.)?(?:\s+(?:di|del|della|dell'|delle|dei|degli|per|alla|all'|ai|agli)"
                     r"\b[^.!?,]{0,120}?)?)\s*\.,?\s+")
# ...or on the speaker's name in capitals (« MARIA ANTONIETTA FARINA COSCIONI, . Chiedo di parlare. »).
IT_NAME = re.compile(r"^\s*(?P<prefix>[A-ZÀ-Ý][A-ZÀ-Ý'\-]{3,}(?: [A-ZÀ-Ý][A-ZÀ-Ý'\-]+){0,5})(?:,\s*,?\s*\.?|\.)\s+")
PAREN = re.compile(r"\(([^()]{1,400})\)")
US_PAREN = re.compile(r"\(([^()]{0,300}\bpermission\b[^()]{0,300})\)")
BRACKET = re.compile(r"\[([^\[\]]{1,300})\]")
PAREN_CHAMBERS = {"assemblee", "senat", "italia"}
MARKS = str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'", "“": '"', "”": '"', "«": '"', "»": '"', "…": "...",
                       "–": "-", "—": "-", "‑": "-"})
PLACEHOLDER = re.compile(r"^(?:intervention uniquement disponible en vidéo|disponible uniquement en vidéo)")
STAGE_PROCEDURAL = re.compile(r"scrutin|séance|adopt|votazione|seduta|vote|amendement|article|fauteuil|présidence")
STAGE_REACTION = re.compile(r"applaudi|applausi|exclamation|protest|rires|sourires|murmure|bruit|brouhaha|commenti|"
                            r"proteste|rumori|interruzion|vifs|vives|huées|mouvements")
SHOUT_WORDS = 20
SEP = re.compile(r"[\s.,;:!?\"'()\-]*")


class Parts(NamedTuple):
    prefix: str | None  # the US speaker prefix or the Italian role label, as written
    presiding: bool     # the prefix names the presiding officer
    spoken: str         # the words said, stage directions out
    stage: str | None   # the stage directions, joined by « | »


class Verdict(NamedTuple):
    category: str
    rule_id: str | None
    candidate: bool
    prefix: str | None
    stage: str | None


def parts(text: str, source: str) -> Parts:
    """The row cut into its speaker prefix (US name, Italian role or name), its spoken words and its stage directions."""
    text = text or ""
    prefix, presiding = None, False
    if source == "us_congress":
        if m := US_PREFIX.match(text):
            prefix, presiding, text = m.group("prefix"), m.group("presiding") is not None, text[m.end():]
        found = US_PAREN.findall(text)
        text = US_PAREN.sub(" ", text)
    else:
        found = []
        if source == "italia" and (m := IT_ROLE.match(text) or IT_NAME.match(text)):
            prefix, text = m.group("prefix"), text[m.end():]
    found += BRACKET.findall(text)
    text = BRACKET.sub(" ", text)
    if source in PAREN_CHAMBERS:
        found += PAREN.findall(text)
        text = PAREN.sub(" ", text)
    return Parts(prefix, presiding, " ".join(text.split()), " | ".join(s.strip() for s in found) or None)


def normalize(s: str) -> str:
    """NFKC, typographic marks folded, casefold, one space, no space before punctuation."""
    s = unicodedata.normalize("NFKC", s).translate(MARKS).casefold()
    s = re.sub(r"\s+([.,;:!?])", r"\1", " ".join(s.split()))
    return s.strip(" -,;:").lstrip(". ")


@lru_cache(maxsize=None)
def _compiled(source: str):
    """The chamber's piece rules as one alternation of named groups, and its lead rules."""
    scope = {k for k, chambers in SCOPES.items() if source in chambers}
    mine = [r for r in RULES if r[2] in scope]
    big = "|".join(f"(?P<g{i}>{r[3]})(?=[\\s.,;:!?\"')\\-]|$)" for i, r in enumerate(mine))
    leads = [(r[0], r[1], re.compile(r[3]), r[4]) for r in LEADS if r[2] in scope]
    return re.compile(big), mine, leads


def chain(norm: str, source: str) -> list[tuple[str, str]] | None:
    """The (rule id, kind) of each piece when the whole utterance reads as a chain of rules, else None."""
    big, mine, _ = _compiled(source)
    pos, n, found = SEP.match(norm, 0).end(), len(norm), []
    while pos < n:
        m = big.match(norm, pos)
        if not m:
            return None
        rule = mine[int(m.lastgroup[1:])]
        found.append((rule[0], rule[1]))
        pos = SEP.match(norm, m.end()).end()
    return found


def decide(norm: str, source: str) -> tuple[str, str | None, bool]:
    """Category, rule id and candidate flag of a normalized utterance."""
    if not norm:
        return "substantive", None, False
    if PLACEHOLDER.match(norm):
        return "placeholder", "fr_video_placeholder", False
    words = norm.count(" ") + 1
    leads = [(rid, kind) for rid, kind, rx, most in _compiled(source)[2] if words <= most and rx.match(norm)]
    for rid, kind in leads:
        if kind in RANK:
            return NAMES[kind], rid, False
    pieces = chain(norm, source) if len(norm) <= 8000 else None
    if pieces and words > SHOUT_WORDS and any(rid.endswith(("_short_exclamation", "_short_question")) for rid, _ in pieces):
        pieces = None  # a long run of exclamations is a speech, not a shout from the floor
    confirmed = sorted((RANK[k], rid) for rid, k in pieces or [] if k in RANK)
    if confirmed:
        rank, rid = confirmed[0]
        return NAMES[next(k for k, v in RANK.items() if v == rank)], rid, False
    if leads:
        return "substantive", leads[0][0], True
    if not pieces:
        return "substantive", None, False
    cand = [rid for rid, k in pieces if k == "candidate"]
    return "substantive", (cand[0] if cand else pieces[0][0]), True


def classify(text: str, source: str) -> Verdict:
    """The row's category, the rule that decided it, its candidate flag, and the evidence cut off its words."""
    p = parts(text, source)
    if p.presiding:
        return Verdict("chair_procedural", "us_prefix_presiding", False, p.prefix, p.stage)
    norm = normalize(p.spoken)
    if not norm and p.stage:
        stage = p.stage.casefold()
        if PLACEHOLDER.match(stage):
            return Verdict("placeholder", "fr_video_placeholder", False, p.prefix, p.stage)
        if STAGE_PROCEDURAL.search(stage):
            return Verdict("chair_procedural", "stage_procedural", False, p.prefix, p.stage)
        if STAGE_REACTION.search(stage):
            return Verdict("reaction", "stage_reaction", False, p.prefix, p.stage)
    category, rule_id, candidate = decide(norm, source)
    if rule_id and rule_id.endswith(("_short_exclamation", "_short_question")) and p.spoken.startswith(("...", "…")):
        category, rule_id, candidate = "substantive", None, False
    return Verdict(category, rule_id, candidate, p.prefix, p.stage)

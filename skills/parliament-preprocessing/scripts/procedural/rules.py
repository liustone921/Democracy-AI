"""Procedural speech rules for the five chambers, and `classify(text, source)`.

The row's spoken words (speaker prefix and stage directions cut off and kept) are normalized; a lead rule decides a
row opening on an unambiguous chair formula, else the row must read as a chain of pieces, each fully matching one rule
of its chamber. SKILL.md section 6 states the method and its validation; the rule tables are in ruleset/.
"""

from __future__ import annotations

import re
import unicodedata
from enum import StrEnum
from functools import cache
from typing import NamedTuple

try:
    from ruleset import LEADS, RULES, SCOPES, Kind, Rule
except ImportError:  # imported as a package module
    from .ruleset import LEADS, RULES, SCOPES, Kind, Rule


class Category(StrEnum):
    CHAIR_PROCEDURAL = "chair_procedural"
    FORMULA_OPINION = "formula_opinion"
    REACTION = "reaction"
    SUBSTANTIVE = "substantive"
    PLACEHOLDER = "placeholder"


CATEGORIES = tuple(c.value for c in Category)
# An item reference (« Emendamento 6.150 Lucchini ») is the chair's, yielding to an opinion in the same turn.
CONFIRMED = {  # kind: (rank, category); a chain takes its piece of lowest rank
    Kind.CHAIR: (0, Category.CHAIR_PROCEDURAL),
    Kind.FORMULA: (1, Category.FORMULA_OPINION),
    Kind.ITEM: (1.5, Category.CHAIR_PROCEDURAL),
    Kind.REACTION: (2, Category.REACTION),
}
SHOUTS = ("_short_exclamation", "_short_question")  # rule id suffixes of a shout from the floor

US_MEMBER = (
    r"(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+(?:[A-Z][A-Za-z'\-]*\.?\s+){0,4}?(?:Mc|Mac|De|Di|Du|La|Le|O')?[A-Z][A-Z'\-]+"
    r"(?:\s+of\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)?"
)
US_PRESIDING = (
    r"The\s+(?:SPEAKER|PRESIDING\s+OFFICER|CHAIR(?:MAN|WOMAN)?|ACTING\s+(?:CHAIR(?:MAN|WOMAN)?|SPEAKER|PRESIDENT)"
    r"|VICE\s+PRESIDENT|PRESIDENT|CLERK)(?:\s+pro\s+tempore)?"
)
US_PREFIX = re.compile(rf"^\s*(?P<prefix>(?P<presiding>{US_PRESIDING})|{US_MEMBER})\.\s*")
# Italian rows open on the speaker's role (« Relatore di minoranza. », « Sottosegretario di Stato per la salute. »).
IT_ROLE = re.compile(
    r"^\s*(?:\.\s*)?(?P<prefix>(?:[A-ZÀ-Ý][A-ZÀ-Ý'\- ]{2,60},\s*,?\s*)?(?:[A-ZÀ-Ý][\w'\-]*,{0,2}\s+){0,4}?(?:[Rr]elat(?:ore|rice)|[Ss]ottosegretari[oa]"
    r"|[Mm]inistr[oa]|[Vv]ice ?[Mm]inistr[oa]|(?:[Vv]ice)?[Pp]resident[ea] della [IVXL]+ [Cc]ommissione|[Qq]uestore"
    r"|[Ss]egretari[oa])(?:\s+f\.\s?f\.)?(?:\s+(?:di|del|della|dell'|delle|dei|degli|per|alla|all'|ai|agli)"
    r"\b[^.!?,]{0,120}?)?)\s*\.,?\s+"
)
# ...or on the speaker's name in capitals (« MARIA ANTONIETTA FARINA COSCIONI, . Chiedo di parlare. »).
IT_NAME = re.compile(r"^\s*(?P<prefix>[A-ZÀ-Ý][A-ZÀ-Ý'\-]{3,}(?: [A-ZÀ-Ý][A-ZÀ-Ý'\-]+){0,5})(?:,\s*,?\s*\.?|\.)\s+")
PAREN = re.compile(r"\(([^()]{1,400})\)")
US_PAREN = re.compile(r"\(([^()]{0,300}\bpermission\b[^()]{0,300})\)")
BRACKET = re.compile(r"\[([^\[\]]{1,300})\]")
PAREN_CHAMBERS = {"assemblee", "senat", "italia"}
MARKS = str.maketrans(
    {
        "’": "'",
        "‘": "'",
        "`": "'",
        "´": "'",
        "“": '"',
        "”": '"',
        "«": '"',
        "»": '"',
        "…": "...",
        "–": "-",
        "—": "-",
        "‑": "-",
    }
)
PLACEHOLDER = re.compile(r"^(?:intervention uniquement disponible en vidéo|disponible uniquement en vidéo)")
STAGE_PROCEDURAL = re.compile(r"scrutin|séance|adopt|votazione|seduta|vote|amendement|article|fauteuil|présidence")
STAGE_REACTION = re.compile(
    r"applaudi|applausi|exclamation|protest|rires|sourires|murmure|bruit|brouhaha|commenti|"
    r"proteste|rumori|interruzion|vifs|vives|huées|mouvements"
)
SHOUT_WORDS = 20
SEP = re.compile(r"[\s.,;:!?\"'()\-]*")


class Parts(NamedTuple):
    prefix: str | None  # the US speaker prefix or the Italian role label, as written
    presiding: bool  # the prefix names the presiding officer
    spoken: str  # the words said, stage directions out
    stage: str | None  # the stage directions, joined by « | »


class Decision(NamedTuple):
    category: Category
    rule_id: str | None
    candidate: bool


class Verdict(NamedTuple):
    category: Category
    rule_id: str | None
    candidate: bool
    prefix: str | None
    stage: str | None


class Chamber(NamedTuple):
    """A chamber's piece rules, compiled as one alternation of named groups, and its lead rules."""

    pieces: re.Pattern[str]
    rules: list[Rule]
    leads: list[tuple[str, Kind, re.Pattern[str], int]]


SUBSTANTIVE = Decision(Category.SUBSTANTIVE, None, False)
PRESIDING = Decision(Category.CHAIR_PROCEDURAL, "us_prefix_presiding", False)
VIDEO_NOTICE = Decision(Category.PLACEHOLDER, "fr_video_placeholder", False)
STAGE_ONLY = (  # a row of stage directions alone: the first test that holds decides
    (PLACEHOLDER.match, VIDEO_NOTICE),
    (STAGE_PROCEDURAL.search, Decision(Category.CHAIR_PROCEDURAL, "stage_procedural", False)),
    (STAGE_REACTION.search, Decision(Category.REACTION, "stage_reaction", False)),
)


def parts(text: str, source: str) -> Parts:
    """The row cut into its speaker prefix (US name, Italian role or name), its spoken words and its stage directions."""
    text = text or ""
    prefix, presiding = None, False
    if source == "us_congress":
        if m := US_PREFIX.match(text):
            prefix, presiding, text = m.group("prefix"), m.group("presiding") is not None, text[m.end() :]
        found = US_PAREN.findall(text)
        text = US_PAREN.sub(" ", text)
    else:
        found = []
        if source == "italia" and (m := IT_ROLE.match(text) or IT_NAME.match(text)):
            prefix, text = m.group("prefix"), text[m.end() :]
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


@cache
def compiled(source: str) -> Chamber:
    """The rules whose scope covers this chamber."""
    scope = {k for k, chambers in SCOPES.items() if source in chambers}
    mine = [r for r in RULES if r.scope in scope]
    big = "|".join(f"(?P<g{i}>{r.pattern})(?=[\\s.,;:!?\"')\\-]|$)" for i, r in enumerate(mine))
    leads = [(r.id, r.kind, re.compile(r.pattern), r.max_words) for r in LEADS if r.scope in scope]
    return Chamber(re.compile(big), mine, leads)


def chain(norm: str, source: str) -> list[tuple[str, Kind]] | None:
    """The (rule id, kind) of each piece when the whole utterance reads as a chain of rules, else None."""
    chamber = compiled(source)
    pos, n, found = SEP.match(norm, 0).end(), len(norm), []
    while pos < n:
        m = chamber.pieces.match(norm, pos)
        if not m:
            return None
        rule = chamber.rules[int(m.lastgroup[1:])]
        found.append((rule.id, rule.kind))
        pos = SEP.match(norm, m.end()).end()
    return found


def decide(norm: str, source: str) -> Decision:
    """Category, rule id and candidate flag of a normalized utterance."""
    if not norm:
        return SUBSTANTIVE
    if PLACEHOLDER.match(norm):
        return VIDEO_NOTICE
    words = norm.count(" ") + 1
    leads = [(rid, kind) for rid, kind, rx, most in compiled(source).leads if words <= most and rx.match(norm)]
    for rid, kind in leads:
        if kind in CONFIRMED:
            return Decision(CONFIRMED[kind][1], rid, False)
    pieces = chain(norm, source) if len(norm) <= 8000 else None
    if pieces and words > SHOUT_WORDS and any(rid.endswith(SHOUTS) for rid, _ in pieces):
        pieces = None  # a long run of exclamations is a speech, not a shout from the floor
    confirmed = sorted((CONFIRMED[k][0], rid, k) for rid, k in pieces or [] if k in CONFIRMED)
    if confirmed:
        _, rid, kind = confirmed[0]
        return Decision(CONFIRMED[kind][1], rid, False)
    if leads:
        return Decision(Category.SUBSTANTIVE, leads[0][0], True)
    if not pieces:
        return SUBSTANTIVE
    cand = [rid for rid, k in pieces if k == Kind.CANDIDATE]
    return Decision(Category.SUBSTANTIVE, cand[0] if cand else pieces[0][0], True)


def classify(text: str, source: str) -> Verdict:
    """The row's category, the rule that decided it, its candidate flag, and the evidence cut off its words."""
    p = parts(text, source)
    norm = normalize(p.spoken)
    if p.presiding:
        decision = PRESIDING
    elif not norm and p.stage and (hit := next((d for test, d in STAGE_ONLY if test(p.stage.casefold())), None)):
        decision = hit
    else:
        decision = decide(norm, source)
        if decision.rule_id and decision.rule_id.endswith(SHOUTS) and p.spoken.startswith(("...", "…")):
            decision = SUBSTANTIVE
    return Verdict(*decision, p.prefix, p.stage)

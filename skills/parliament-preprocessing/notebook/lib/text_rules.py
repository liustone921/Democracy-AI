"""Pure text rules: normalization and verified repairs, quality flags, speaker prefixes, stage directions, keys."""

import hashlib
import re
import unicodedata
from enum import StrEnum
from typing import NamedTuple

import pandas as pd


class Repair(NamedTuple):
    name: str
    pattern: re.Pattern[str]
    replacement: str


REPAIRS = (
    Repair("vis_a_vis", re.compile(r"([Vv])is-Ã -vis"), r"\1is-à-vis"),
    Repair("bric_a_brac", re.compile(r"([Bb])ric-Ã -brac"), r"\1ric-à-brac"),
    Repair("stray_a_circumflex", re.compile(r"(?<=[.!?]) Â (?=[A-Z])"), " "),
)
MOJIBAKE = r"Ã.|Â[\s ]|â[€™œ]"
CONTROL = r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]"
URL = r"(?i)https?://|www\."
LETTER = r"[^\W\d_]"
VIDEO = (
    r"intervention uniquement disponible en vid[eé]o\.?"
    r"(?: consulter la vid[eé]o en cliquant (?:sur la miniature|ici))?\.?"
)
VIDEO_PAREN = r"\(disponible uniquement en vid[eé]o\)"

NAME = (
    r"(?:[A-Z]\.|(?:Mc|Mac|O'|D'|De|Di|Du|La|Le|Lo|Del|Des|Van|Von)?[A-Z][A-Z'\-]*[A-Z]"
    r"(?:-(?:Mc|Mac|De|Di|La|Le|Lo|Del|Des)?[A-Z][A-Z'\-]*)?|De|La|Del|Van|Von)"
)
US_MEMBER = rf"(?:Mr|Mrs|Ms|Miss|Dr|Madam)\.?\s+(?:Manager\s+)?{NAME}(?:\s+{NAME})*(?:\s+of\s+[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)?"
US_PRESIDING = (
    r"The\s+(?:SPEAKER|PRESIDING\s+OFFICER|CHAIR(?:MAN|WOMAN)?|ACTING\s+(?:CHAIR(?:MAN|WOMAN)?|SPEAKER|"
    r"PRESIDENT)|VICE\s+PRESIDENT|PRESIDENT)(?:\s+pro\s+tempore)?(?:\s+\([^()]{1,80}\))?"
)
PREFIX = {
    "us_congress": re.compile(rf"^(?:(?P<presiding>{US_PRESIDING})|(?P<member>{US_MEMBER}))\.\s*"),
    "italia": re.compile(r"^(?P<member>\((?=[^()]*[A-Z])[^()a-z]{1,40}\))\.\s*"),
}

PASSAGE = re.compile(r"[(\[]([^()\[\]]{1,400})[)\]]")
SEGMENT_SPLIT = re.compile(r"\s*[–—]\s*|\.\s*-\s*|\s-\s")


class MarkerType(StrEnum):
    APPLAUSE = "Applaudissements"
    PROTESTS = "Protestations"
    EXCLAMATIONS = "Exclamations"
    LAUGHTER = "Rires"
    INTERRUPTION = "Interruption"
    SUSPENSION = "Suspension"
    OTHER_REACTION = "Autre réaction"
    PROCEDURE = "Procédure"


class Marker(NamedTuple):
    type: MarkerType
    pattern: re.Pattern[str]
    count_column: str  # the sitting table's count of this type
    is_reaction: bool


def marker(type: MarkerType, pattern: str, count_column: str, is_reaction: bool = True) -> Marker:
    return Marker(type, re.compile(pattern, re.IGNORECASE), count_column, is_reaction)


MARKERS = (  # one passage segment takes every type it matches, in this order
    marker(
        MarkerType.APPLAUSE,
        r"\b(applaudissements|applaudit|applaudissent|applausi|applause|applauding)\b",
        "n_applause",
    ),
    marker(MarkerType.PROTESTS, r"\b(protestations|proteste|huées)\b", "n_protests"),
    marker(
        MarkerType.EXCLAMATIONS,
        r"\bexclamations\b|^hon\.? members\b|\buna voce\b|\bsi levan?o (una )?voc",
        "n_exclamations",
    ),
    marker(MarkerType.LAUGHTER, r"\b(rires|sourires|laughter|si ride|risate)\b|\bilarit", "n_laughter"),
    marker(MarkerType.INTERRUPTION, r"^((vives|nouvelles) )?(interruptions?|interruzion[ei])\b", "n_interruptions"),
    marker(
        MarkerType.SUSPENSION, r"^la (séance\b.*\bsuspendue|seduta\b.*\bsospesa)", "n_suspensions", is_reaction=False
    ),
    marker(
        MarkerType.OTHER_REACTION,
        r"\b(murmures|brouhaha|commenti|approbations?|dénégations?|apostrofi)\b"
        r"|mêmes mouvements|mouvements (sur|divers)",
        "n_other_reactions",
    ),
    marker(
        MarkerType.PROCEDURE,
        r"^(l['’]|les |ces |cet |cette |le |la )?(sous-)?(amendements?|articles?|motions?|propositions?|projets?"
        r"|ensemble)\b.*\b(adopté|adoptée|adoptés|adoptées|rejeté|rejetée|rejetés|rejetées|retiré|retirée"
        r"|retirés|retirées)\b|^il est procédé\b|^la séance est (ouverte|levée|reprise)\b|\bau fauteuil\b"
        r"|^segue la (votazione|chiama)\b|^vedi (votazioni|l['’]allegato|calendario)\b"
        r"|^(è|e|sono) (approvat|respint)|^cos[iì] rimane stabilito|\bha segnalato che non (è|e) riuscit"
        r"|\bottemperano\b|\basked and was given permission\b|\brevise and extend\b",
        "n_procedure_notes",
        is_reaction=False,
    ),
)
INTENSITY = re.compile(r"\b(vivissimi|vivi|vives|vive|vifs|vif|prolungati|prolong|loud)", re.IGNORECASE)
EXTENT = re.compile(
    r"(sur (quelques|plusieurs|certains|de nombreux|tous les) bancs"
    r"|sur (quelques|plusieurs|certaines|de nombreuses) travées|\bgenerali\b)",
    re.IGNORECASE,
)
REACTIONS = tuple(m.type.value for m in MARKERS if m.is_reaction)


def normalize(text: str) -> tuple[str, list[str]]:
    """text_for_model and the names of the rules that changed it: NFC, whitespace, then the verified repairs."""
    rules, out = [], unicodedata.normalize("NFC", text)
    if out != text:
        rules.append("nfc")
    spaced = " ".join(out.split())
    if spaced != out:
        rules.append("whitespace")
    out = spaced
    if "Ã" not in out and "Â" not in out:
        return out, rules
    for repair in REPAIRS:
        fixed = repair.pattern.sub(repair.replacement, out)
        if fixed != out:
            rules.append(repair.name)
            out = fixed
    return out, rules


def flags(raw: pd.Series, text: pd.Series) -> pd.DataFrame:
    """Quality flags of each row: encoding candidates on the raw text, the rest on text_for_model."""
    words = text.str.split().str.len()
    return pd.DataFrame(
        {
            "is_blank": text.str.len() == 0,
            "has_no_letters": ~text.str.contains(LETTER, regex=True),
            "has_url": text.str.contains(URL, regex=True),
            "mojibake_candidate": raw.str.contains(MOJIBAKE, regex=True),
            "unresolved_mojibake": text.str.contains(MOJIBAKE, regex=True),
            "has_replacement_character": text.str.contains("�", regex=False),
            "has_control_character": text.str.contains(CONTROL, regex=True),
            "n_chars": text.str.len().astype("int32"),
            "n_words": words.astype("int32"),
            "le3_words": words <= 3,
            "le5_words": words <= 5,
        }
    )


class Speaker(NamedTuple):
    speaker_prefix: str | None  # as written
    is_presiding_officer: bool
    text_body: str  # the text without the prefix


def speaker(text: str, source: str) -> Speaker:
    """The row's speaker prefix, whether it names the presiding officer, and the text without it."""
    rx = PREFIX.get(source)
    m = rx.match(text) if rx else None
    if not m:
        return Speaker(None, False, text)
    g = m.groupdict()
    return Speaker(g.get("presiding") or g["member"], g.get("presiding") is not None, text[m.end() :])


class StageMarker(NamedTuple):
    """One recognized marker; passages and segments are numbered from 1 in reading order, unrecognized ones included,
    as the reference SQL numbers them in its direction_id."""

    passage: int
    segment: int
    direction_text: str
    marker_type: str
    intensity_wording: str | None
    extent_wording: str | None


def stage_directions(text: str) -> tuple[list[StageMarker], str]:
    """The recognized markers and the text with their passages cut out."""
    if "(" not in text and "[" not in text:
        return [], text
    markers, kept, last = [], [], 0
    for i, m in enumerate(PASSAGE.finditer(text), 1):
        found = []
        for j, raw in enumerate(SEGMENT_SPLIT.split(m.group(1)), 1):
            seg = raw.strip("() ")
            if not seg or len(raw) > 250:
                continue
            for kind in MARKERS:
                if kind.pattern.search(seg):
                    a, e = INTENSITY.search(seg), EXTENT.search(seg)
                    found.append(StageMarker(i, j, seg, kind.type.value, a and a.group(1).lower(), e and e.group(1)))
        if found:
            markers += found
            kept.append(text[last : m.start()])
            last = m.end()
    if not markers:
        return markers, text
    kept.append(text[last:])
    return markers, " ".join(" ".join(kept).split())


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def group_text(text: str) -> str:
    """The validation grouping form: NFKC, casefold, one space; punctuation and accents kept."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def broad_text(text: str) -> str:
    """The team's older broad key (models/src/prepare.py norm_key): lowercase, non-word runs to a space, digits to 0."""
    return re.sub(r"\d+", "0", re.sub(r"[^\w]+", " ", text.lower())).strip()

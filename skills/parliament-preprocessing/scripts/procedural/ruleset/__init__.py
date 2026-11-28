"""The procedural rule set: piece rules and lead rules, one module per language, each rule typed (`Rule`, `Lead`);
fr_objects holds the objects a French chair verb takes.

Patterns read normalized text (rules.normalize) and match one piece; within a chamber the list order is the
alternation order, so specific rules come first.
"""

from . import en, fr, it
from .common import SCOPES, Kind, Lead, Rule, Scope

RULES = fr.FR + en.UK + en.US + en.EN + it.IT
# A row that opens on an unambiguous chair formula is the chair's turn, whatever it says next (up to the word cap).
LEADS = fr.LEADS + en.LEADS + it.LEADS

__all__ = ["LEADS", "RULES", "SCOPES", "Kind", "Lead", "Rule", "Scope"]

"""The objects a French chair formula takes: a chair verb with any other complement is a member's speech."""

from .common import a, alts

# « je suis saisi d'indignation » and « nous en sommes au stade de la loi » take none of them.
FR_ITEM = alts(
    "amendements?",
    "sous-? ?amendements?",
    "articles?",
    "alinéas?",
    "titres?",
    "chapitres?",
    "sections?",
    "dispositions?",
    "missions?",
    "crédits",
    "parties?",
    "programmes?",
    "motions?",
    "demandes?",
    "propositions?",
    "projets?",
    "textes?",
    "rapports?",
    "résolutions?",
    "conclusions?",
    "questions?",
    "interpellations?",
    "réponses?",
    "explications? de vote",
    "rappels? au règlement",
    "votes?",
    "scrutins?",
    "discussions?",
    "examen",
    "débats?",
    "travaux",
    "séances?",
    "lectures?",
    "orateurs?",
    "oratrices?",
    "inscrits?",
    "inscrites?",
    "porte-parole",
    "groupes?",
    "interventions?",
    "auditions?",
    "candidatures?",
    "observations?",
    "ordre du jour",
    "parole",
    "nominations?",
    "désignations?",
    "élections?",
    "appel nominal",
    "procédure",
    "lignes?",
)
TITLE_FR = r"(?:m\.|mm\.|mmes?\b|monsieur\b|madame\b)"  # the next speaker, a chair's object too
# Determiners, elided or not: « d'une », « à l'», « aux », « de ces ».
DET_FR = (
    r"(?:(?:à|de|d'|du|des|au|aux|la|le|les|l'|nos|notre|votre|vos|ce|cet|cette|ces|une?|aucune?)(?: |(?<='))){0,2}"
)
COUNT_FR = (
    r"(?:\d+|(?:[a-z]+-)*(?:une?|deux|trois|quatre|cinq|six|sept|huit|neuf|dix|onze|douze|treize|quatorze|quinze|seize"
    r"|vingt|trente|quarante|cinquante|soixante|cent)s?|[a-zé]+ièmes?|plusieurs|nombreu(?:x|ses)|autres?|nouvel(?:le)?s?"
    r"|nouveaux|premi(?:er|ère)s?|derni(?:er|ère)s?|seule?s?|ultimes?|grand|certain|longue|seconde?s?|prochaine?s?)"
)
# « une série d'amendements », « au terme de nos travaux »: a word that leads to the object.
LEADS_TO = alts("séries?", "nombre", "terme", "fin", "suite", "reste", "ensemble", "présentation", r"cours(?: \w+)?")
ITEM_FR = rf"{DET_FR}(?:{COUNT_FR} ){{0,3}}(?:{LEADS_TO} {DET_FR}(?:{COUNT_FR} ){{0,3}})?(?:{FR_ITEM}\b|{TITLE_FR})"
# The chair is seized by a group, its president, a member or the government, then of the object.
SEIZED_BY = (
    rf"par (?:le |la |les |l')?(?:(?:groupes?|présidente?s?|gouvernement|commission|rapporteure?s?)\b|{TITLE_FR})"
)
SEIZED_OF = rf"(?:(?:à nouveau|de nouveau|également|donc|à l'instant|enfin),? )*(?:{SEIZED_BY}{a(200)}?,? )?{ITEM_FR}"
ADVERB_FR = r"(?:(?:donc|maintenant|à présent|enfin|ensuite|désormais),? )*"

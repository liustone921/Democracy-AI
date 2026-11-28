"""The rules of the Assemblée and the Sénat."""

from .common import EXCL, NO, NUM, NUMS, QUESTION, TAIL, Kind, Lead, Rule, Scope, a, alts
from .fr_objects import ADVERB_FR, ITEM_FR, SEIZED_OF

VOC_FR = (
    r"(?:(?:monsieur|madame|messieurs|mesdames|mademoiselle)(?: (?:le|la|les|et))?(?: [\w'\-]+){0,4}"
    r"|(?:mes|mon|ma) (?:très )?(?:chers?|chères?) collègues?|(?:chers?|chères?) collègues?)"
)
COLL = r"(?:(?:mes |mon |ma )?(?:très )?(?:chers?|chères?) collègues?)"
OPT_FR = (
    rf"(?:,? (?:{VOC_FR}|pour les mêmes raisons{a(60)}|pour la même raison{a(40)}|par cohérence|par coordination"
    r"|par voie de conséquence|en conséquence|par conséquent|comme la commission|comme le gouvernement"
    r"|que la commission|que le gouvernement|de la commission|du gouvernement|également|aussi|donc|bien sûr"
    r"|naturellement|évidemment|pour ma part|à mon tour|de même|cette fois|à titre personnel|comme en commission"
    r"|comme précédemment|que précédemment|que pour (?:l'|les |le |la )(?:sous-)?amendements?"
    + a(60)
    + r"|avec (?:l'|les |le |la )(?:sous-)?(?:amendements?|articles?|précédents?)"
    + a(60)
    + rf"|(?:sur|à|aux) (?:cet|ces|l'|les|le|ce|la) ?(?:sous-)?(?:amendements?|articles?|motion|demande{a(30)}|texte)"
    rf"(?: identiques?)?(?:{NO} ?{NUMS})?))*"
)
ADOPTED = r"(?:adoptée?s?|rejetée?s?|repoussée?s?|réservée?s?)"

FR_REACTIONS = alts(
    "très bien",
    "bravo",
    "eh oui",
    "ah oui",
    "oh oui",
    "mais oui",
    "eh non",
    "ah non",
    "oh non",
    "mais non",
    "c'est vrai",
    "c'est faux",
    "c'est exact",
    "c'est inexact",
    "c'est juste",
    "tout à fait",
    "tout à fait d'accord",
    "exactement",
    "exact",
    "absolument",
    "absolument pas",
    "parfaitement",
    "très juste",
    "bien sûr",
    "bien sûr que si",
    "bien sûr que non",
    "mais bien sûr",
    "évidemment",
    "excellent",
    "(?:il|elle) a raison",
    "vous avez raison",
    "en effet",
    "effectivement",
    "pas du tout",
    "n'importe quoi",
    "c'est n'importe quoi",
    "et voilà",
    "ben voyons",
    "ah bon",
    "et alors",
    "quel rapport",
    "quel est le rapport",
    "cela n'a rien à voir",
    "ça n'a rien à voir",
    "ce n'est pas vrai",
    "ce n'est pas le sujet",
    "ce n'est pas la question",
    "hors sujet",
    "scandaleux",
    "c'est scandaleux",
    "c'est un scandale",
    "honteux",
    "c'est honteux",
    "quelle honte",
    "c'est une honte",
    "hélas",
    "heureusement",
    "tant mieux",
    "dommage",
    "c'est dommage",
    "justement",
    "caricature",
    "incroyable",
    "lamentable",
    "baratin",
    "mensonge",
    "bonne question",
    "très bonne question",
    "excellente question",
    "ça, c'est vrai",
    "ça c'est vrai",
    "c'est sûr",
    "c'est clair",
    "c'est évident",
)
FR_ANSWERS = alts(
    "oui",
    "non",
    "si",
    "bien",
    "bon",
    "d'accord",
    "soit",
    "entendu",
    "parfait",
    "je vous en prie",
    "s'il vous plaît",
    "pourquoi",
    "comment",
    "lesquels",
    "lesquelles",
    "quand",
    "combien",
    "certes",
    "voilà",
    "volontiers",
    "je termine",
    "nous sommes d'accord",
    "je suis d'accord",
    "j'en suis d'accord",
)

FR = [
    Rule(
        "fr_floor_give",
        Kind.CHAIR,
        Scope.FR,
        rf"(?:(?:dans|pour|sur|en|au nom de|avant de|après|à la demande de) {a(150)}, )?(?:la parole (?:est|et) (?:donc |maintenant |à nouveau )?(?:à|a) ?|je (?:vous )?(?:donne|redonne|cède|passe) (?:maintenant |donc |à nouveau |tout de suite )?la parole|vous avez (?:maintenant |donc )?la parole|vous gardez la parole|(?:veuillez |vous pouvez )poursuivre|poursuivez){a(300)}",
    ),
    Rule(
        "fr_floor_ask",
        Kind.CHAIR,
        Scope.FR,
        rf"(?:{VOC_FR},? )?(?:je (?:vous )?demande (?:à nouveau |de nouveau )?la parole{a(120)}|me permettez-vous de vous interrompre{a(60)}|acceptez-vous de lever le gage{a(40)}|le gage est levé|veuillez poser votre question|quelle est votre question{a(40)}\?|y a-t-il un orateur contre{a(80)}|y a-t-il (?:d'autres|des) demandes? (?:d'intervention|de parole|d'explication de vote){a(60)}|sur quel article du règlement {a(80)}|j'informe (?:le sénat|l'assemblée) que{a(600)}|(?:j'ai l'honneur (?:et le plaisir )?de |je suis heureux de |je suis heureuse de )?saluer la présence{a(400)}|je salue la présence{a(400)}|par amendement n° {NUM}{a(300)} propose{TAIL}|rappel au règlement|acte (?:vous )?est donné de {a(250)}|la (?:réserve|priorité) est (?:ordonnée|de droit))",
    ),
    Rule(
        "fr_sitting",
        Kind.CHAIR,
        Scope.FR,
        rf"(?:la séance (?:est|sera) (?:ouverte|suspendue|reprise|levée|close)|la séance, suspendue{a(80)}, est reprise|la suspension est de droit|(?:je vais |nous allons |je )?suspend(?:s|re) (?:la séance|nos travaux){a(80)}|nous allons (?:donc |maintenant )?(?:interrompre|suspendre|lever|reprendre) (?:nos travaux|la séance)|nous (?:les )?reprendrons\b){a(160)}",
    ),
    Rule(
        "fr_vote_put",
        Kind.CHAIR,
        Scope.FR,
        rf"(?:je (?:vais )?(?:maintenant |donc |à présent |enfin )?(?:les |le |la )?mets? aux voix|je vais (?:maintenant |donc |à présent )?(?:les |le |la )?mettre aux voix|(?:il va être|il est|nous allons) (?:maintenant )?procéd(?:é|er) au (?:vote|scrutin)|je consulte (?:l'assemblée|le sénat)|nous (?:allons )?pass(?:ons|er) au vote){a(400)}",
    ),
    Rule(
        "fr_vote_result",
        Kind.CHAIR,
        Scope.FR,
        rf"voici,? (?:donc )?le résultat (?:du dépouillement )?du scrutin{a(400)}|(?:nombre de votants|nombre de suffrages exprimés|suffrages exprimés|majorité absolue(?: des suffrages exprimés)?|pour l'adoption|contre|pour|abstentions?):? ?\d+|(?:l'assemblée(?: nationale)?|le sénat) (?:a|n'a pas) adopté{a(150)}|le scrutin est (?:ouvert|clos|annoncé){a(80)}|personne ne demande plus à voter|j'invite {a(40)}secrétaires{a(150)}|(?:en application de {a(100)}, )?je constate que (?:le vote|le débat|l'amendement|l'article|la proposition|le projet|l'ensemble|la motion|le sous-amendement|l'unanimité){a(150)}",
    ),
    Rule(
        "fr_adopted",
        Kind.CHAIR,
        Scope.FR,
        rf"(?:l'|les |le |la )(?:sous-)?(?:amendements?|articles?|ensemble|motion|proposition|projet|crédits)(?: identiques?)?(?:{NO} ?{NUMS})?(?: (?:de|du|des) {a(80)})?,? (?:est|sont|n'est pas|ne sont pas) (?:donc )?{ADOPTED}(?:,? (?:modifiée?s?|à l'unanimité|conformes?))?",
    ),
    Rule(
        "fr_seized",
        Kind.CHAIR,
        Scope.FR,
        rf"(?:(?:je suis (?:à nouveau )?saisie? |j'ai été saisie? |nous sommes saisis |sur (?:l'|le |la |les |ces |cet ){a(150)}, je suis saisie? )(?={SEIZED_OF})|je n'ai été saisie? d'aucune(?= {ITEM_FR})){a(500)}",
    ),
    Rule(
        "fr_amendment_read",
        Kind.CHAIR,
        Scope.FR,
        rf"(?:l'|le )(?:sous-)?amendement (?:n[°o] ?)?{NUM}{a(1500)}(?:est|sont) (?:ainsi libellés?|présentés? par){TAIL}",
    ),
    Rule(
        "fr_amendment_state",
        Kind.CHAIR,
        Scope.FR,
        rf"(?:il s'agit (?:donc )?de )?(?:l'|le |les |cet |ces )(?:sous-)?amendements?(?: identiques?)?,?{NO} ?{NUMS}(?:{a(200)} (?:est|sont|n'est pas|ne sont pas) (?:également |donc )?(?:défendus?|retirés?|tombés?|soutenus?|devenus? sans objet|satisfaits?|identiques?|en discussion commune|rédactionnels?|de coordination|de précision|de conséquence|un amendement de \w+){a(60)}|{a(200)} (?:a|ont) le même objet|{a(200)} (?:tombe|tombent|n'a plus d'objet)|,? (?:également|aussi)|{a(200)} peuvent faire l'objet d'une présentation groupée)?",
    ),
    Rule(
        "fr_amendment_ask",
        Kind.FORMULA,
        Scope.FR,
        rf"(?:{VOC_FR},? )?(?:(?:l'|le |les |cet |ces )(?:sous-)?amendements?{a(120)} (?:est|sont)-(?:il|ils|elle|elles) (?:maintenus?|défendus?|soutenus?|retirés?)|(?:maintenez|retirez)-vous {a(120)}|(?:votre|mon|notre|cet) amendement est-il (?:maintenu|défendu|retiré)|acceptez-vous de (?:le |les )?retirer{a(80)}|sont-ils défendus|est-il défendu){a(40)}",
    ),
    Rule(
        "fr_consequence",
        Kind.CHAIR,
        Scope.FR,
        rf"en conséquence,? {a(250)}(?:est|sont|demeure|demeurent) (?:ainsi )?(?:supprimée?s?|rédigée?s?|rétablie?s?|modifiée?s?|insérée?s?|sans objet){a(150)}|en conséquence,? {a(150)}(?:tombe|tombent|n'a plus d'objet|n'ont plus d'objet|devient sans objet|deviennent sans objet){a(60)}",
    ),
    Rule(
        "fr_article_status",
        Kind.CHAIR,
        Scope.FR,
        rf"la commission a (?:supprimé|maintenu la suppression{a(80)} de) (?:l'|cet )article{a(60)}|(?:l'|cet )article{a(60)} (?:a été supprimé|ne fait l'objet d'aucun amendement|demeure supprimé|a été adopté conforme){a(100)}|les autres dispositions {a(150)} ne font pas l'objet de la (?:deuxième|nouvelle|troisième) lecture",
    ),
    Rule(
        "fr_agenda",
        Kind.CHAIR,
        Scope.FR,
        rf"(?:l'ordre du jour appelle{a(800)}|prochaine séance{a(1500)}|(?:la suite de|la discussion){a(60)} est renvoyée{a(150)}|nous (?:en )?(?:venons|passons|arrivons|abordons|reprenons|poursuivons|revenons) (?={ADVERB_FR}{ITEM_FR})(?:à|au|aux|maintenant|à présent|la discussion|l'examen|le débat|nos travaux|la séance|les questions)\b{a(400)}|nous allons (?:maintenant |à présent )?(?:aborder|examiner|passer|procéder|poursuivre|reprendre|en venir|lever|interrompre|suspendre)\b(?=,? sur le rapport|(?: un instant)? {ITEM_FR}){a(300)}|(?:le sénat|l'assemblée) va (?:maintenant )?(?:examiner|procéder|aborder){a(300)}|nous (?:en )?avons (?:terminé|achevé|fini)\b{a(200)}|la discussion générale(?: commune)? est close{a(150)}|(?:le débat|la discussion) est clos(?:e)?|(?:la commission|le gouvernement) n'ayant pas {a(150)}|j'appelle (?:maintenant|à présent|donc|ensuite)?,? ?(?:dans le texte {a(60)}, )?(?:l'article|les articles|l'amendement|les amendements|les crédits|le titre|la mission|la motion|la question|la discussion|le chapitre|l'état|en discussion|dans le texte){a(400)}|aucun orateur n'est inscrit{a(150)}|(?:sur l'article {NUM}, )?(?:de nombreux|plusieurs|\d+|deux|trois|quatre|cinq|six|sept|huit) orateurs? (?:sont|est) inscrits?{a(150)}|(?:cet après-midi|ce matin|ce soir|hier),? l'assemblée a {a(800)}|le compte rendu (?:analytique |intégral )*de la précédente séance{a(300)}|le procès-verbal (?:est|de la){a(200)}|il n'y a pas d'(?:observation|opposition){a(60)}|il en est ainsi décidé|personne ne demande (?:plus )?la parole{a(120)}|la parole n'est plus demandée{a(60)}|l'ordre du jour est épuisé|j'ai reçu,? (?:de|du) (?:m\. le |mme la )?(?:premier ministre|président|présidente|gouvernement){a(600)}|le vote (?:sur {a(100)})?est réservé|la réserve est de droit|nous en sommes (?=(?:à|au|aux) ?{ITEM_FR})(?:à|au|aux) {a(150)})",
    ),
    Rule(
        "fr_chapter", Kind.CHAIR, Scope.FR, rf"(?:titre|chapitre|section) (?:[ivxlc]+|premier|préliminaire)\b{a(150)}"
    ),
    Rule(
        "fr_article_read",
        Kind.CHAIR,
        Scope.FR,
        rf"article (?:{NUM}|premier|unique)(?: bis| ter| quater)?\.? - .{{0,8000}}",
    ),
    Rule(
        "fr_time",
        Kind.CHAIR,
        Scope.FR,
        rf"(?:{VOC_FR},? )?(?:(?:il (?:vous )?(?:faut|va falloir) (?:vraiment |maintenant )?|veuillez |merci de |je vous (?:prie|demande|invite) (?:de |à )|vous devez |il vous faut )(?:bien )?(?:conclure|terminer|vous (?:taire|calmer|asseoir)|laisser (?:parler|l'orat\w+|s'exprimer|terminer){a(30)}|écouter{a(30)}|respecter (?:votre|le) temps{a(40)}|revenir au sujet)|votre temps de parole est (?:écoulé|épuisé|terminé|dépassé)|temps écoulé|votre temps (?:est|de parole est) (?:écoulé|épuisé)|vous avez (?:dépassé|épuisé) votre temps(?: de parole)?|concluez|vous avez (?:encore )?(?:\w+ )?(?:secondes|minutes?)(?: pour conclure)?|il (?:vous )?reste{a(40)}(?:secondes|minutes?))(?:,? {VOC_FR})?",
    ),
    Rule(
        "fr_order",
        Kind.CHAIR,
        Scope.FR,
        rf"(?:{COLL},? (?:s'il vous plaît|je vous en prie)|(?:s'il vous plaît|je vous en prie),? {COLL}|(?:{COLL},? )?(?:un peu de silence|silence|du calme|un peu de calme|calmez-vous|laissez parler {a(40)}|seule? {a(40)} a la parole|écoutez l'orat\w+|ne l'interrompez pas)(?:,? {COLL})?|{COLL}!)",
    ),
    Rule(
        "fr_motion",
        Kind.CHAIR,
        Scope.FR,
        rf"(?:je|nous) demand(?:e|ons) (?:une suspension(?: de séance)?|la suspension|un scrutin public|la réserve|la priorité|la clôture|le renvoi en commission|la vérification du quorum){a(120)}",
    ),
    Rule(
        "fr_opinion_ask",
        Kind.FORMULA,
        Scope.FR,
        rf"(?:et |donc |alors |mais )?(?:quel est|quelle est)(?:,? (?:donc|maintenant|alors|dès lors|en définitive|finalement|dans ces conditions|à présent|enfin|en conséquence),?)? l'avis (?:du gouvernement|de la commission|des commissions|du rapporteur|de la rapporteure|de m\. le rapporteur|de mme la rapporteure){a(200)}\?|(?:et )?(?:le gouvernement|la commission)\?|la commission (?:souhaite|souhaiterait) (?:connaître|entendre) l'avis du gouvernement{a(60)}|(?:la commission|je|nous) sollicit(?:e|ons) l'avis du gouvernement{a(60)}|la commission s'en remet à l'avis du gouvernement{a(60)}",
    ),
    Rule(
        "fr_opinion",
        Kind.FORMULA,
        Scope.FR,
        rf"(?:(?:à défaut|sinon|faute de quoi|à défaut de retrait|à titre personnel|pour ma part|en conséquence|par conséquent|dès lors|donc),? )?(?:(?:(?:la commission|le gouvernement|nous|elle|il) (?:émet|a émis|avons émis|émettons|donne|donnons|a donné|exprime|émettra|est|sommes|reste|restons|demeure)|j'(?:émets|émettrai|ai émis|exprime)|je (?:donne|suis|reste|demeure)|j'y suis|nous y sommes|(?:le gouvernement|la commission) y est)(?: donc| également| aussi| bien sûr| naturellement)? (?:un |le même )?(?:avis )?|(?:l'|mon |notre )avis(?: de la commission| du gouvernement)? est (?:donc |également |aussi )?|(?:l'|un |même |c'est un )?avis (?:de la commission |du gouvernement )?|il est |c'est )?(?:très |plutôt |donc |également |aussi |tout à fait |évidemment |bien sûr |naturellement )?(?:favorable|défavorable)s?{OPT_FR}|la commission (?:a repoussé|a rejeté|a accepté|a adopté|n'a pas examiné) (?:cet|ces|l') ?(?:sous-)?amendements?{OPT_FR}",
    ),
    Rule(
        "fr_same",
        Kind.FORMULA,
        Scope.FR,
        rf"(?:(?:même amendement|même sujet|même chose){a(60)},? (?:donc )?)?(?:même avis|avis identique|avis conforme|même position|même argumentation|même argument|même vote)(?: (?:défavorable|favorable|que la commission|que le gouvernement|que le rapporteur|que la rapporteure|que m\. le rapporteur|que mme la rapporteure))?{OPT_FR}|(?:le gouvernement|la commission|je) (?:partage|suit|suis) l'avis (?:défavorable |favorable )?(?:de la commission|du gouvernement|du rapporteur|de la rapporteure|du rapporteur général|de la rapporteure générale|de m\. le rapporteur|de mme la rapporteure){OPT_FR}|(?:le gouvernement|la commission|je|nous) (?:s'en remet|m'en remets|nous en remettons|s'en remettra) (?:donc |également )?à la sagesse{a(80)}|(?:avis de )?sagesse(?: positive| bienveillante)?{OPT_FR}",
    ),
    Rule(
        "fr_withdrawal_ask",
        Kind.FORMULA,
        Scope.FR,
        rf"(?:(?:demande de|je demande le|la commission demande le|le gouvernement demande le|j'en demande le|nous en demandons le|je sollicite le) )?retrait(?: de cet amendement| de ces amendements)?{OPT_FR}(?:,? (?:sinon|à défaut|faute de quoi|ou)?,? (?:avis )?défavorable)?{OPT_FR}|je vous (?:invite|demande) (?:à|de) (?:bien vouloir )?le retirer{OPT_FR}(?:,? (?:sinon|à défaut)?,? (?:avis |j'émettrai un avis )?défavorable)?{OPT_FR}",
    ),
    Rule(
        "fr_defended",
        Kind.FORMULA,
        Scope.FR,
        rf"(?:(?:oui|non),? )?(?:{VOC_FR},? )?(?:(?:il|elle|ils|elles|cet amendement|l'amendement|ces amendements|les amendements|le sous-amendement|ce sous-amendement|mon amendement|notre amendement|amendement)(?: est| sont)? )?(?:également |aussi |donc |bien |toujours )?(?:défendue?s?|soutenue?s?){OPT_FR}|(?:il|elle) l'est{OPT_FR}|(?:ils|elles) le sont{OPT_FR}|(?:cet amendement|il|l'amendement) (?:se justifie|est justifié) par son (?:texte même|objet même|propre texte){OPT_FR}|(?:cet amendement|il|l'amendement) (?:a été|est|a déjà été) (?:déjà )?(?:défendu|présenté|soutenu){OPT_FR}|je l'ai (?:déjà )?défendu{OPT_FR}",
    ),
    Rule(
        "fr_kind",
        Kind.FORMULA,
        Scope.FR,
        rf"(?:(?:il s'agit (?:également |aussi |encore |donc )?d'un|c'est (?:également )?un|cet amendement est un|il est(?: également| aussi)?|cet amendement est|ce sont (?:des|également des)|il s'agit (?:également )?de|ils sont(?: également)?) )?(?:(?:sous-)?amendements? )?(?:purement |simplement )?(?:rédactionnels?|de (?:coordination|précision(?: rédactionnelle)?|cohérence(?: rédactionnelle)?|clarification|conséquence|correction|simplification|toilettage|forme|codification|repli|rectification{a(40)})|techniques?|coordination|précision|cohérence|codification|(?:amendement de )?rétablissement){OPT_FR}",
    ),
    Rule(
        "fr_withdraw",
        Kind.FORMULA,
        Scope.FR,
        rf"(?:(?:oui|non|eh bien|bien|soit|d'accord),? )?(?:{VOC_FR},? )?(?:je (?:le|la|les|l') (?:retire|maintiens|reprends)(?: également| donc| aussi)?|je retire (?:donc |également )?(?:l'|mon |cet |notre |ces |mes |les )?(?:sous-)?(?:amendements?)?(?:{NO} ?{NUMS})?|je maintiens (?:l'|mon |cet |notre |ces |mes |les )?(?:sous-)?amendements?(?:{NO} ?{NUMS})?|nous (?:le|les) (?:retirons|maintenons|reprenons)|(?:il|ils|l'amendement|cet amendement) (?:est|sont) (?:également |donc |aussi )?(?:retirés?|maintenus?)|retirée?s?|maintenue?s?|je ne le retire pas){OPT_FR}",
    ),
    Rule(
        "fr_vote_intent",
        Kind.FORMULA,
        Scope.FR,
        rf"(?:le groupe|les groupes|mon groupe|notre groupe|les membres du groupe){a(100)} (?:vote|votera|voteront|votent|s'abstient|s'abstiendra|s'abstiennent|ne votera pas|ne prend pas part au vote|ne prendra pas part au vote)(?: (?:pour|contre|en faveur de cet amendement|cet amendement|ce texte|cet article|l'amendement|l'article|le texte|également|aussi|donc|bien sûr))*|le groupe {a(80)} (?:également|aussi|de même)|(?:nous|je) (?:voterons|votons|voterai|nous abstiendrons|m'abstiendrai|m'abstiens) (?:pour|contre)?(?: (?:cet amendement|ce texte|cet article|l'amendement|l'article|le texte|également|aussi|donc))*",
    ),
    Rule("fr_reaction", Kind.REACTION, Scope.FR, rf"{FR_REACTIONS}[?!.]*"),
    Rule(
        "fr_shout_procedure",
        Kind.CANDIDATE,
        Scope.FR,
        r"(?:suspension(?: de séance)?|article \d+(?: de la constitution)?|quorum|scrutin public|la clôture|au vote|on vote|votons|vote)[?!.]*",
    ),
    Rule("fr_yes_no", Kind.CANDIDATE, Scope.FR, rf"{FR_ANSWERS}(?=[.?,]|$)[?.]*"),
    Rule(
        "fr_recall_rules",
        Kind.CANDIDATE,
        Scope.FR,
        rf"je (?:vous )?rappelle (?:que|à|aux)\b{a(250)}(?:scrutin|règlement|temps de parole|article \d+|avis de la commission|explications? de vote|conférence des présidents|orateurs?|amendements?|séance|ordre du jour|lecture){a(250)}",
    ),
    Rule(
        "fr_thanks_speaker",
        Kind.CHAIR,
        Scope.FR,
        r"(?:merci(?: beaucoup| bien)?|je vous remercie(?: beaucoup)?),? (?!monsieur le président|madame la présidente|madame le président)(?:monsieur|madame|mon cher collègue|ma chère collègue|cher collègue|chère collègue|mes chers collègues)(?: [\w'\-]+){0,4}(?=[.…]|$)",
    ),
    Rule(
        "fr_thanks",
        Kind.FILLER,
        Scope.FR,
        rf"(?:merci(?: beaucoup| bien| infiniment)?|je vous remercie(?: beaucoup)?|nous vous remercions)(?:,? {VOC_FR})?",
    ),
    Rule("fr_vocative", Kind.FILLER, Scope.FR, rf"{VOC_FR}"),
    Rule("fr_short_exclamation", Kind.REACTION, Scope.FR, EXCL),
    Rule("fr_short_question", Kind.REACTION, Scope.FR, QUESTION),
]

LEADS = [
    Lead(
        "fr_chair_opener",
        Kind.CHAIR,
        Scope.FR,
        rf"(?:la parole est (?:à|a)\b|je (?:vais (?:maintenant )?)?mets? aux voix|je vais (?:maintenant |donc )?mettre aux voix|je suis saisie? (?=d){ITEM_FR}|la séance est (?:ouverte|suspendue|reprise|levée)|l'ordre du jour appelle|voici,? (?:donc )?le résultat du scrutin|personne ne demande (?:plus )?la parole|la discussion générale est close|je donne (?:maintenant )?la parole)",
        120,
    ),
    Lead(
        "fr_heading",
        Kind.CHAIR,
        Scope.FR,
        rf"\"? ?(?:(?:article|articles) (?:{NUM}|premier|unique|additionnel{a(80)}|liminaire)|(?:titre|chapitre|section|sous-section) (?:[ivxlc]+|{NUM}|premier|préliminaire){a(150)}|(?:après|avant) l'article {NUM}{a(40)}|(?:seconde|première) partie{a(100)}|état [a-z]\b{a(100)})[.\"]*$",
        30,
    ),
    Lead(
        "fr_amendment_purpose",
        Kind.CANDIDATE,
        Scope.FR,
        r"(?:cet|l')amendement (?:n° \S+ )?(?:vise|tend|a pour objet|a pour objectif)",
        60,
    ),
]

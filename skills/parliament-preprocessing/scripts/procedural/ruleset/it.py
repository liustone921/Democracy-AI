"""The rules of the Camera dei deputati."""

from .common import EXCL, Kind, Lead, Rule, Scope, a, alts

VOC_IT = (
    r"(?:signor[a]? (?:president(?:e|essa)|ministr[oa]|sottosegretari[oa]|vicepresidente|relat(?:ore|rice))"
    r"|president(?:e|essa)|onorevol[ei](?: colleghi| colleghe)?(?: [\w'\-]+){0,3}|(?:cari |care )?colleg(?:hi|he|a)"
    r"(?: [\w'\-]+){0,2}|deputat[oa](?: [\w'\-]+){0,2}|(?:sotto)?segretari[oa](?: [\w'\-]+){0,2}|ministr[oa](?: [\w'\-]+){0,2})"
)
OPT_IT = (
    rf"(?:,? (?:{VOC_IT}|anche|pure|quindi|altrimenti (?:il )?parere contrario|o parere contrario|su(?:l|ll'|lla|i|gli|lle)? ?(?:tutti )?"
    rf"(?:gli |i |l'|il |la |le )?(?:sub)?(?:emendament[oi]|ordin[ei] del giorno|articol[oi]|proposte emendative|mozion[ei]){a(80)}))*"
)

# What the chair takes note of: that someone acts, or what a member just said; a member takes note of the government's
# position too, then argues (« prendo atto del parere contrario, non ritiro l'ordine del giorno »).
NOTED_IT = (
    r"(?:,? (?:quindi|dunque|pertanto|altres[iì]|infine|inoltre|anche),?)*"
    r"(?:,? che\b| (?:della|delle|del|dei|di) (?:sua|sue|suo|vostri|vostre|vostra|tale)\b| di quanto da lei\b"
    r"| della precisazione\b| della posizione della questione di fiducia\b"
    r"| (?:il |la |i |le |gli |l')(?:deputat|rappresentant|onorevol|presentator|relat|sottosegretari|ministr)\w*)"
)
IT_REACTIONS = alts(
    "bravo",
    "brava",
    "bravi",
    "bravissimo",
    "(?:bene|benissimo|molto bene)(?=!)",
    "vergogna",
    "vergognatevi",
    "vergognati",
    "basta",
    "buffone",
    "buffoni",
    "pagliacci",
    "non (?:e|è) vero",
    "giusto",
    "esatto",
    "esattamente",
    "bugiardo",
    "ridicolo",
    "venduti",
    "dimissioni",
    "ma dai",
)
IT_ANSWERS = alts(
    "s[iì]",
    "no",
    "prego",
    "certo",
    "va bene",
    "sta bene",
    "d'accordo",
    "perfetto",
    "presidente",
    "signor presidente",
    "benissimo",
)

IT = [
    Rule(
        "it_floor_give",
        Kind.CHAIR,
        Scope.IT,
        rf"(?:prego,? )?(?:ne )?ha (?:la )?facolt[aà](?: di [\w']+{a(200)})?{a(60)}|ha chiesto (?:di (?:parlare|intervenire)|la parola){a(300)}|(?:e|è) iscritt[oa] a parlare{a(200)}|sono iscritti a parlare{a(200)}|(?:(?:il|la|i) |l')?(?:ministr[oa]|sottosegretari[oa]|viceministr[oa]|presidente|rappresentante|relat\w+|deputat[oa]|onorevole|collega){a(250)} (?:ha|hanno) facolt[aà] di [\w']+{a(200)}|do la parola{a(200)}|ha la parola{a(200)}|prego,? {VOC_IT}|poi,? (?:l'onorevole|il deputato|la deputata|il collega|la collega) {a(60)}|onorevole {a(40)}, la presidenza lo consente{a(150)}|la presidenza lo consente{a(150)}|non vi sono altri iscritti a parlare{a(300)}",
    ),
    Rule(
        "it_floor_ask",
        Kind.CHAIR,
        Scope.IT,
        rf"(?:(?:s[iì]|no),? )?(?:{VOC_IT},? )?(?:(?:non )?insisto{a(60)} )?e chiedo di parlare{a(80)}|su (?:che )?cosa(?:,? {VOC_IT})?\?|(?:{VOC_IT},? )?chiedo (?:di parlare|la parola){a(150)}|(?:sull'ordine dei lavori|per un richiamo al regolamento|per richiamo al regolamento|per fatto personale|per dichiarazione di voto)|a che titolo\?|su (?:che )?cosa\?|per quale motivo\?",
    ),
    Rule(
        "it_time",
        Kind.CHAIR,
        Scope.IT,
        rf"(?:{VOC_IT},? |[\w'\-]+, )?(?:la (?:invito|prego)(?: nuovamente)?(?:,? {VOC_IT},?)? (?:a|di) concludere|concluda|deve concludere|dovrebbe concludere|si avvii (?:a|alla) conclusione|ha esaurito il (?:suo )?tempo|ha terminato il (?:suo )?tempo|vada a concludere|il (?:suo )?tempo (?:e|è) (?:scaduto|esaurito|finito)|tempo|ha ancora {a(30)}(?:secondi|minut[oi]))(?:,? (?:{VOC_IT}|per favore|per cortesia|però|[\w'\-]+(?: [\w'\-]+)?(?=[.!…]|$)))*",
    ),
    Rule(
        "it_order",
        Kind.CHAIR,
        Scope.IT,
        rf"(?:(?:onorevoli )?colleghi|la prego|per favore|per cortesia|silenzio|un po' di silenzio|si rivolga alla presidenza|lasciate parlare{a(40)}|si accomodi|prenda posto|la richiamo all'ordine{a(60)}|richiamo all'ordine{a(60)})(?:,? (?:{VOC_IT}|per favore|per cortesia|colleghi))*|(?:onorevole|deputat[oa]|collega) [\w'\-]+(?: [\w'\-]+)?(?=[!?.…]|$)|prego(?:,? (?:prosegua|continui|vada avanti|andiamo avanti|concluda)(?: pure)?)?(?:,? {VOC_IT})?(?=[.!…]|$)|(?:prosegua|continui|vada avanti|andiamo avanti)(?: pure)?(?:,? {VOC_IT})?|sta bene|autorizzat[oa]|(?:{VOC_IT},? )?accetta la riformulazione{a(60)}\?",
    ),
    Rule(
        "it_vote",
        Kind.CHAIR,
        Scope.IT,
        rf"passiamo (?:a|ai|al|alla|alle|all'|agli|allo)\b{a(300)}|(?:indico|ìndico|indìco) la votazione{a(400)}|dichiaro (?:aperta|chiusa) la votazione|comunico il risultato della votazione{a(80)}|la camera (?:approva|respinge|non approva)|(?:presenti|votanti|astenuti|maggioranza|hanno votato s[iì]|hanno votato no),? \d+|(?:pongo|metto) in votazione{a(300)}|prendo atto(?={NOTED_IT}){a(300)}|avverto che{a(400)}|la votazione (?:e|è) (?:aperta|chiusa)|l'ordine del giorno reca{a(800)}|si riprende la discussione|la parola (?:prima |ora |adesso )?(?:al|alla|all'|ai) {a(100)}|(?:mi )?scusi,? (?:onorevole|deputat[oa]|collega|ministr[oa]|sottosegretari[oa])(?: [\w'\-]+){{0,3}}|(?:mi )?scusate,? colleghi",
    ),
    Rule(
        "it_item",
        Kind.ITEM,
        Scope.IT,
        rf"(?:(?:sull')?(?:emendamento|subemendamento|l'emendamento|ordine del giorno|l'ordine del giorno|articolo)(?: [\w'\-]+){{0,4}}(?: n\.)? ?\d[\w.\-/]*(?: [\w'\-]+){{0,3}}(?: (?:e|è) stato (?:ritirato|respinto|approvato|accantonato))?|a pagina \d+{a(60)})(?!.*\?)",
    ),
    Rule(
        "it_agenda",
        Kind.CHAIR,
        Scope.IT,
        rf"la seduta (?:comincia|è aperta|e aperta|è sospesa|e sospesa|riprende|è tolta|e tolta|è chiusa|termina|e ripresa|è ripresa){a(120)}|presidenza del(?:la)? (?:vice)?president\w+{a(80)}|(?:e|è) l'ultim[oa] (?:iscritt[oa]|intervento){a(150)}|(?:sospendo|tolgo|riprendo) la seduta{a(150)}|missioni|(?:segretari[oa],? )?legge il processo verbale{a(150)}|(?:il|la) deputat[oa] segretari[oa]{a(60)} (?:a dare|da) lettura{a(150)}|invito {a(60)}a dare lettura del processo verbale{a(150)}|se non vi sono osservazioni,? il processo verbale si intende approvato|comunico che{a(800)}|ulteriori comunicazioni all'assemblea saranno pubblicate{a(150)}|(?:seguito della )?discussione (?:del|della|dei|delle|sul|sulla|sulle|sui)\b{a(800)}|svolgimento di {a(200)}|annun(?:z|c)io (?:della|del|dell'|delle|dei|di) {a(200)}|chiedo (?:l'autorizzazione a depositare|che la presidenza autorizzi){a(300)}|il seguito (?:del dibattito|della discussione|dell'esame) (?:e|è) rinviato{a(150)}|(?:sono|e|è) cos[iì] esaurit[ioae]{a(200)}|(?:dichiaro )?chiusa la discussione{a(150)}|nessun altro chiedendo di (?:parlare|intervenire){a(300)}|(?:invito|prego) (?:il|la|i|le) (?:relat\w+|rappresentant\w+ del governo|governo|president\w+ della commissione){a(60)} (?:ad|a) esprimere (?:il parere|i pareri|il proprio parere){a(150)}|risulta pertanto in missione{a(300)}|(?:pertanto )?i deputati in missione sono{a(300)}|ordine del giorno della prossima seduta{a(800)}",
    ),
    Rule(
        "it_opinion_ask",
        Kind.FORMULA,
        Scope.IT,
        rf"(?:e |ed )?(?:il governo|la commissione|il relatore(?: di minoranza| per la maggioranza)?|la relatrice(?: di minoranza| per la maggioranza)?|i relatori(?: di minoranza)?)\?|qual (?:e|è) il parere (?:del governo|della commissione|del relatore|della relatrice|dei relatori){a(150)}\?|il parere del governo\?|il governo (?:conferma|accede|accetta|accoglie|mantiene){a(100)}\?|(?:l')?emendamento [\w'\-]+(?: [\w'\-]+)?\?|(?:a pagina \d+,? )?(?:sull')?(?:emendamento|subemendamento|ordine del giorno|articolo aggiuntivo)(?: [\w'\-]+){{0,4}}(?: n\.)? ?\d[\w.\-/]*(?: [\w'\-]+){{0,3}}\?|(?:relat(?:ore|rice)|sottosegretari[oa]|ministr[oa]|viceministr[oa])(?: [\w'\-]+){{0,2}}\?",
    ),
    Rule(
        "it_opinion",
        Kind.FORMULA,
        Scope.IT,
        rf"(?:(?:il |esprimo |esprimiamo )?parere (?:(?:e|è) |del governo (?:e|è) |della commissione (?:e|è) )?(?:favorevole|contrario|conforme{a(80)}){OPT_IT}|(?:favorevole|contrario|contraria){OPT_IT}|(?:mi|ci) rimett(?:o|iamo) all'(?:assemblea|aula){a(40)}|(?:il governo|la commissione) si rimette all'(?:assemblea|aula){a(40)}|(?:la commissione|il governo) (?:raccomanda|esprime) {a(150)}|i pareri sono conformi{a(150)}|conforme al parere (?:espresso )?(?:dal|dalla|dai) relat\w+{a(40)}|ritir(?:o|iamo) (?:l'|il |la |gli |i )?(?:sub)?(?:emendamento|ordine del giorno|articolo aggiuntivo){a(80)}|accett(?:o|iamo) la riformulazione{a(100)}|(?:e|è) stato ritirato|invit(?:o|iamo) al ritiro{a(60)}|il parere del governo (?:e|è) conforme a quello (?:espresso )?(?:dal|della|dai) relat\w+{a(40)}|conforme al relatore|accolto|accolti|accetto|accettato|non accetto|(?:lo|li|la) ritiro|insisto per la votazione{a(120)}|non insisto(?: per la votazione)?{a(80)}|(?:s[iì]|no),? (?:{VOC_IT},? )?(?:insisto|non insisto){a(120)}|il governo (?:accetta|accoglie|non accetta){a(120)}|lo mantengo|mi riservo di intervenire in sede di replica)",
    ),
    Rule(
        "it_endorse",
        Kind.FORMULA,
        Scope.IT,
        rf"(?:anch'io |solo )?per sottoscrivere{a(150)}|chiedo di (?:aggiungere la mia firma|sottoscrivere){a(150)}",
    ),
    Rule(
        "it_vote_intent",
        Kind.FORMULA,
        Scope.IT,
        rf"(?:{a(80)}per )?(?:annuncio|dichiaro|esprimo|annunciare|dichiarare|esprimere) (?:il |a nome del gruppo {a(60)} il )?(?:mio )?voto (?:favorevole|contrario|di astensione){a(120)}",
    ),
    Rule("it_reaction", Kind.REACTION, Scope.IT, rf"{IT_REACTIONS}[?!.]*"),
    Rule("it_short_answer", Kind.CANDIDATE, Scope.IT, rf"{IT_ANSWERS}(?=[.?!,;]|$)[?!.]*"),
    Rule(
        "it_thanks_member",
        Kind.CHAIR,
        Scope.IT,
        r"(?:grazie|la ringrazio|ringrazio)(?:,? (?:(?:l')?onorevole|(?:il |la )?deputat[oa]|(?:il |la )?collega|(?:il |la )?ministr[oa]|(?:il |la )?(?:sotto|vice)?segretari[oa]|(?:il |la )?viceministr[oa]|(?:il |la )?relat(?:ore|rice))(?: [\w'\-]+){0,3})",
    ),
    Rule("it_thanks", Kind.FILLER, Scope.IT, rf"(?:grazie(?: mille)?|la ringrazio)(?:,? {VOC_IT})?"),
    Rule("it_vocative", Kind.FILLER, Scope.IT, VOC_IT),
    Rule("it_short_exclamation", Kind.REACTION, Scope.IT, EXCL),
]

LEADS = [
    Lead(
        "it_chair_opener",
        Kind.CHAIR,
        Scope.IT,
        r"(?:passiamo (?:dunque |ora |quindi )?(?:ai voti|alla votazione|all'esame|all'emendamento|agli (?:identici )?emendamenti|all'articolo|all'ordine del giorno|agli ordini del giorno|alle dichiarazioni|all'interpellanza|all'interrogazione|alla discussione)|(?:indico|ìndico|indìco) la votazione|ha chiesto di (?:parlare|intervenire)|(?:e|è) iscritt[oa],? a parlare|ne ha facolt[aà]|la seduta (?:comincia|è aperta|e aperta|riprende|è ripresa|e ripresa|è sospesa|e sospesa)|avverto che|dichiaro (?:aperta|chiusa)|nessun altro chiedendo di (?:parlare|intervenire)|il seguito del dibattito)",
        80,
    ),
]

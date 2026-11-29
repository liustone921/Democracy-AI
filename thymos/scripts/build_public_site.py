"""Stage Thymos with our aggregate results (thymos/results/) into a new directory outside the checkout.

Model-derived figures come from the aggregate tables alone; quotes, seats, the replay's dots and the
2027 scenarios stay illustrative. Never import the research builders or read their ignored data.js/replay.js/groups.js.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "thymos" / "app"
CHAMBERS = [
    ("assemblee", "Assemblée nationale", "Assemblée"), ("senat", "Sénat", "Sénat"),
    ("uk_commons", "House of Commons", "Commons"), ("us_congress", "US Congress", "Congress"),
    ("italia", "Camera dei deputati", "Camera"),
]
THEMES = "economy finance social immigration europe climate health institutions defense digital".split()
ASSETS = {"index.html", "data.js", "replay.js", "groups.js", "public-demo.css",
          "logos/thymos-favicon.svg", "img/hemicycle.jpg", ".nojekyll"}


RESULTS = ROOT / "thymos" / "results"
APP_ID = {"italie": "italia"}  # the results tables call the Camera "italie", the app "italia"
THEME_KEY = {"economie_emploi": "economy", "finances_publiques": "finance", "retraites_social": "social",
             "immigration_asile": "immigration", "europe_souverainete": "europe", "climat_energie": "climate",
             "sante_crise_sanitaire": "health", "institutions_democratie": "institutions",
             "international_defense": "defense", "numerique_ia_info": "digital"}
MIN_SCORED = 500  # a year with fewer scored substantive speeches is a gap in the model's coverage
ILLUSTRATIVE = "Illustrative example, not a result"


def table(name: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO((RESULTS / name).read_text(encoding="utf-8"))))


def measure(chamber: str) -> str:
    return "nrc" if chamber == "italie" else "model"


def r(x: float, k: int = 3) -> float:
    return round(float(x), k)


def angry_series() -> dict[str, list[list]]:
    """Angry share of substantive speech, % per scored year, from category_shares_annual.csv."""
    out: dict[str, list[list]] = {}
    for row in table("category_shares_annual.csv"):
        c = row["chamber_id"]
        if row["category"] == "angry" and row["measure"] == measure(c) and int(row["n"]) >= MIN_SCORED:
            out.setdefault(APP_ID.get(c, c), []).append([int(row["year"]), r(float(row["share"])*100, 2), int(row["n"])])
    return {k: sorted(v) for k, v in out.items()}


def slope(points: list[list]) -> dict:
    """OLS of the annual angry share on the year, per decade, 95% CI from the slope's standard error."""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    n, mx, my = len(xs), sum(xs)/len(xs), sum(ys)/len(ys)
    sxx = sum((x-mx)**2 for x in xs)
    b = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/sxx
    resid = sum((y-my-b*(x-mx))**2 for x, y in zip(xs, ys))
    se = math.sqrt(resid/(n-2)/sxx)
    return {"slope": r(b*10, 2), "ci": r(1.96*se*10, 2), "mean": r(my, 2),
            "n": sum(p[2] for p in points), "span": [xs[0], xs[-1]], "years": n}


def themes() -> list[dict]:
    """Per chamber and theme: angry share minus the chamber's mean over themes (pt), 2013-2019, topic_heat.csv."""
    rows = [x for x in table("topic_heat.csv") if x["reading"] == "substantive" and x["measure"] == measure(x["chamber_id"])]
    out = []
    for c in sorted({x["chamber_id"] for x in rows}):
        cr = [x for x in rows if x["chamber_id"] == c]
        total = sum(int(x["n"]) for x in cr)
        mean = sum(float(x["angry"])*int(x["n"]) for x in cr)/total*100
        for x in cr:
            v, lo, hi = (float(x[k])*100 for k in ("angry", "lo", "hi"))
            clear = lo > mean or hi < mean
            out.append({"w": "toute la période", "s": APP_ID.get(c, c), "theme": THEME_KEY[x["theme"]], "n": int(x["n"]),
                        "anger": r(v-mean, 2), "anger_ci": r((hi-lo)/2, 2), "anger_q": .01 if clear else 1.,
                        "att": r(int(x["n"])/total*100, 1), "att_ci": 0., "att_q": 1.,
                        "att_mean": r(int(x["n"])/total*100, 1), "anger_mean": r(mean, 2)})
    return out


def opposition() -> dict:
    """Opposition minus majority, pooled with group and period fixed effects, opposition_gap.csv."""
    pick = {"assemblee": ("assemblee_applause", "ai"), "uk_commons": ("commons_pmq_address", "ai"),
            "italia": ("italy_prefix", "nrc")}
    rows = table("opposition_gap.csv")
    out = {}
    for chamber, (src, m) in pick.items():
        x = next(x for x in rows if x["source"] == src and x["measure"] == m and x["period"].startswith(("pooled", "all")))
        out[chamber] = {"eff": r(x["effect"], 2), "ic": r((float(x["hi"])-float(x["lo"]))/2, 2),
                        "lo": r(x["lo"], 2), "hi": r(x["hi"], 2), "n": int(x["n"]), "n_opp": int(x["n_opp"]),
                        "measure": m, "what": src}
    return out


def contagion() -> dict:
    """Lag-1 slope of the anger index on the previous speech's, minus within-sitting shuffles, contagion.csv."""
    out = {}
    for x in table("contagion.csv"):
        if x["measure"] == "ai" and x["variant"] in ("all", "different_theme"):
            out.setdefault(x["chamber"], {})[x["variant"]] = {
                "excess": r(x["excess"]), "lo": r(x["excess_lo"]), "hi": r(x["excess_hi"]), "n": int(x["n_pairs"])}
    return out


def regime(series: dict) -> dict:
    """The Assemblée under its relative majority (June 2022 on) against the rest, regimes.csv; rise, rise_since_2013.csv."""
    reg = {(x["chamber"], x["regime"], x["measure"]): x for x in table("regimes.csv")}
    a = reg[("assemblee", "relative_majority_2022", "angry")]
    rise = {(x["chamber"], x["end"]): x for x in table("rise_since_2013.csv")
            if x["measure"] == "model" and x["reading"] == "substantive" and x["window"] == "one year"}
    sem = [{"s": str(y), "gap": v, "an": v, "se": None, "ic": 0., "na": n, "ns": 0} for y, v, n in series["assemblee"]]
    return {"source": "thymos/results/regimes.csv (assemblee, relative_majority_2022, angry: points of angry share, "
                      "regime against the rest); yearly angry share: category_shares_annual.csv",
            "did": r(a["effect"], 2), "ci": r((float(a["hi"])-float(a["lo"]))/2, 2), "slope_gap": [0, 0],
            "sem": sem, "senat2024": {},
            "uk": {k: {"eff": r(x["effect"], 2), "lo": r(x["lo"], 2), "hi": r(x["hi"], 2)}
                   for (c, k, m), x in reg.items() if c == "uk_commons" and m == "ai"},
            "rise": {k: {"rel": r(float(x["rel"])*100, 1), "lo": r(float(x["rel_lo"])*100, 1),
                         "hi": r(float(x["rel_hi"])*100, 1)} for k, x in
                     (("2019", rise[("assemblee", "2019")]), ("2023", rise[("assemblee", "2023")]))}}


def model_scores() -> dict:
    rows = table("model_scores.csv")
    board = [x for x in rows if x["check"] == "leaderboard"]
    return {"source": "thymos/results/model_scores.csv (leaderboard CCC; held-out human-rating checks)",
            "versions": [{"id": x["version"], "label": x["version"], "V": float(x["valence"]), "A": float(x["arousal"]),
                          "shipped": x["version"] == "swap_bag"} for x in board],
            "held_out": [{"what": x["check"], "V": float(x["valence"]) if x["valence"] else None,
                          "A": float(x["arousal"]) if x["arousal"] else None} for x in rows if x["check"] != "leaderboard"],
            "speech": {"id": "example", "chambre": "assemblee", "date": "2014-06-01", "synthetic": True,
                       "text": "This invented example asks for a clear budget and an open debate.",
                       "V": .5, "A": .5, "V_k3": .5, "A_k3": .5}}


def pm(v: float, ci: float) -> str:
    return f"{v:+.2f} ± {ci:.2f}"


def answers(trends: dict, reg: dict, opp: dict, cont: dict, heat: list[dict]) -> dict:
    t = trends
    hot = sorted({h["theme"] for h in heat if sum(1 for g in heat if g["theme"] == h["theme"]
                  and g["anger_q"] < .05 and g["anger"] > 0) >= 3})
    rise = reg["rise"]
    names = {"senat": "Sénat", "uk_commons": "Commons", "us_congress": "Congress"}
    lag = ", ".join(f"{names[s]} {cont[s]['all']['excess']:+.3f}" for s in names)
    return {
        "curves": (f"Since 2013, in the Assemblée nationale alone: its angry share rises by {rise['2023']['rel']:+.0f}% "
                   f"from 2013 to 2023 [{rise['2023']['lo']:+.0f}, {rise['2023']['hi']:+.0f}], flat to 2019 "
                   f"({rise['2019']['rel']:+.0f}%). Over every scored year, points per decade: Congress "
                   f"{pm(t['us_congress']['w']['slope'], t['us_congress']['w']['ci'])} "
                   f"({t['us_congress']['w']['span'][0]}-{t['us_congress']['w']['span'][1]}), Commons "
                   f"{pm(t['uk_commons']['w']['slope'], t['uk_commons']['w']['ci'])}, Camera (word list) "
                   f"{pm(t['italia']['w']['slope'], t['italia']['w']['ci'])}."),
        "regime": (f"A change of regime, not a spike: since June 2022, under a relative majority, the Assemblée's angry "
                   f"share is {pm(reg['did'], reg['ci'])} points above the rest of the period. Anger also carries "
                   f"from one speech to the next within a sitting (excess lag-1 slope, SD: {lag})."),
        "groups": (f"Losing power angers a side, never a whole chamber: opposition minus majority, anger index, "
                   f"Assemblée {pm(opp['assemblee']['eff'], opp['assemblee']['ic'])} SD, Commons question time "
                   f"{pm(opp['uk_commons']['eff'], opp['uk_commons']['ic'])} SD; Camera, word list "
                   f"{pm(opp['italia']['eff'], opp['italia']['ic'])} points. The hemicycle is illustrative."),
        "home1": f"Since 2013, the Assemblée alone: {rise['2023']['rel']:+.0f}% angry share to 2023",
        "home2": f"The 2022 relative majority: {pm(reg['did'], reg['ci'])} points of angry share",
        "hot": hot}


def site_data() -> tuple[dict, dict, dict]:
    """Every model figure from thymos/results/; quotes, seats, replay dots and scenarios illustrative."""
    series = angry_series()
    trends = {s: {"w": slope(v), "full": slope(v)} for s, v in series.items()}
    heat, opp, cont, reg = themes(), opposition(), contagion(), regime(series)
    ids = [c[0] for c in CHAMBERS]
    data = {
        "public_demo": True, "model_version": "swap_bag (CCC 0.64 valence, 0.71 arousal)",
        "chambers": [{"id": s, "name": n, "short": short} for s, n, short in CHAMBERS],
        "unit": "angry share: % of substantive speeches with zV <= -0.5 and zA >= +0.5 (Camera: NRC word list)",
        "yearly": {"source": f"thymos/results/category_shares_annual.csv (angry, substantive; years with at least "
                             f"{MIN_SCORED} scored speeches)", "data": series},
        "trends": {"source": "computed by build_public_site.py from thymos/results/category_shares_annual.csv: OLS of the annual "
                             "angry share on the year over every scored year, points per decade, 95% CI", "data": trends},
        "oppeffect": {"source": "thymos/results/opposition_gap.csv (pooled, group and period fixed effects; "
                                "anger index in SD, Camera in word-list points)", "data": opp},
        "contagion": {"source": "thymos/results/contagion.csv (anger index, excess over within-sitting shuffles)",
                      "data": cont},
        "horizon": {"source": "thymos/results/topic_heat.csv (angry share by theme minus the chamber's mean, "
                              "2013-2019, points; attention = share of themed speeches, %)", "data": heat},
        "juin2022": reg, "model": model_scores(), "answers": answers(trends, reg, opp, cont, heat),
    }
    data["scenarios"] = {"source": ILLUSTRATIVE, "illustrative": True, "base_avant": 4., "repere_2017": [-.04, .09],
        "data": [
            {"id": "A_sans_majorite", "pt": [.6, 1.45, 2.3], "pct": [15, 36, 57], "hyp": ILLUSTRATIVE},
            {"id": "B_majorite_retrouvee", "pt": [-.4, -.1, .2], "pct": [-10, -2, 5], "hyp": ILLUSTRATIVE},
            {"id": "C_groupe_passe_opposition", "pt": [.4, .9, 1.4], "pct": [10, 22, 35], "hyp": ILLUSTRATIVE}]}
    sentence = {"t": "This invented example calls for fair services, a clear budget and an open debate.",
                "g": 2.2, "d": "2014-06-01", "synthetic": True}
    for name, keys in (
        ("ex_year", [s+"|"+str(p[0]) for s in ids for p in series[s]]),
        ("ex_theme", [s+"|"+t for s in ids for t in THEMES]),
        ("ex_sem", ["assemblee|"+p["s"] for p in reg["sem"]])):
        data[name] = {"source": ILLUSTRATIVE, "data": {k: [dict(sentence)] for k in keys}}
    return data, replay_fixture(ids), groups_fixture(sentence)


def replay_fixture(ids: list[str]) -> dict:
    """Illustrative dots: the replay draws single speeches, which the public site never carries."""
    replay = {"public_demo": True, "illustrative": True, "months0": "2008-01", "groups": [], "src": {}, "ch": {}}
    for i, s in enumerate(ids):
        replay["src"][s] = {"v_mean": .5, "v_sd": .1, "a_mean": .5, "a_sd": .1, "n": 1728}
        replay["ch"][s] = {}
        for t in range(144):
            dots = bytes(v for q in range(36) for v in
                         (45+(q*17+t*3+i*11) % 165, 45+(q*13+t*5+i*7) % 165, 0))
            replay["ch"][s][str(t)] = [
                round(.5+.03*math.sin(t/9+i), 3), round(.5+.04*math.cos(t/11+i), 3),
                36, base64.b64encode(dots).decode("ascii")]
    return replay


def groups_fixture(sentence: dict) -> dict:
    """Illustrative hemicycles: no per-group table is published."""
    groups = {"public_demo": True, "illustrative": True, "src": ILLUSTRATIVE, "data": {}, "sent": {}, "seats": {}, "order": {}}
    for s, names, years in (("assemblee", ["COM", "SOC", "UDI", "LR"], range(2007, 2014)),
                            ("italia", ["PD", "M5S", "LEGA", "FDI"], range(2018, 2023))):
        groups["order"][s] = names
        groups["data"][s], groups["seats"][s] = {}, {}
        for year in years:
            groups["data"][s][str(year)] = {
                name: {"n": 120, "colere": round(1.8+j*.22+(year % 3)*.06, 2),
                       "ic": .10, "camp": "gouvernement" if j % 2 else "opposition",
                       "valence": .5, "arousal": .5, "fiable": True} for j, name in enumerate(names)}
            groups["seats"][s][str(year)] = {name: 24+j*5 for j, name in enumerate(names)}
        for name in names:
            groups["sent"][s+"|"+name] = [dict(sentence, grp=name)]
    return groups

# The app's labels written for the private data's units, set to what our results measure.
RESULT_LABELS = [
    ("a:`Yes, in the Camera (${fr(TR.italia.w.slope,2,true)} per decade). Stronger in the Congress.`", "a:T.answers.home1"),
    ("a:`The balance of power: a ${fr(T.juin2022.did,2,true)} point gap since June 2022`", "a:T.answers.home2"),
    (" An ordinary spike fades within ${fr(T.halflife.data.assemblee.hl,2)} months.", ""),
    ("(v-1.6)/(3.0-1.6)", "(v-0)/(24-0)"), ("[1.8,2.2,2.6,3.0].forEach", "[0,6,12,18,24].forEach"),
    ("(v-1.65)/(3.0-1.65)", "(v-0)/(24-0)"),
    (">2008-2019: slope window<", ">Angry share, % of substantive speeches · slope over every scored year<"),
    ("Same group: in government, then in opposition", "Opposition minus majority"),
    ("Share of anger words, %", "Anger index in SD (Camera: word-list points), 95% interval"),
    ("Rising in 3+ chambers", "Angrier than average in 3+ chambers"),
    ("q:'And in 2027?'", "q:'And in 2027? (illustrative)'"),
]


def replace_once(text: str, pattern: str, replacement: str, flags: int = 0) -> str:
    text, n = re.subn(pattern, lambda _: replacement, text, flags=flags)
    if n != 1:
        raise ValueError("App structure changed: review public adaptation for " + pattern[:70])
    return text


def public_html() -> str:
    html = (APP / "app.html").read_text(encoding="utf-8")
    html = re.sub(r'<link[^>]+href="https://[^"]+"[^>]*>', "", html)
    head = (
        '<title>Thymos</title>'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'self\'; '
        'script-src \'self\' \'unsafe-inline\'; style-src \'self\' \'unsafe-inline\'; '
        'img-src \'self\' data:; connect-src \'none\'; font-src \'self\'; '
        'object-src \'none\'; base-uri \'none\'; form-action \'none\'">'
        '<meta name="referrer" content="no-referrer">'
        '<link rel="icon" href="logos/thymos-favicon.svg" type="image/svg+xml">')
    html = html.replace("<title>Thymos</title>", head)
    html = html.replace("</head>", '<link rel="stylesheet" href="public-demo.css">\n</head>')
    html = replace_once(html, r"function screen8\(\).*?\nfunction hl", "function hl", re.S)
    html = replace_once(html, r"^async function score8\(\).*?$", "", re.M)
    html = replace_once(html, r"function measureCard\(\).*?\nfunction bindMeasure", "function bindMeasure", re.S)
    html = replace_once(html, r"async function measure\(\).*?\n/\* ---- Flag", "/* ---- Flag", re.S)
    html = replace_once(html, r"^const SRVCMD=.*?$", "", re.M)
    html = html.replace("localStorage", "demoStorage").replace("sessionStorage", "demoStorage")
    html = html.replace("Emmanuel", "Demo analyst").replace(">EM</button>", ">DA</button>")
    html = html.replace("A test speech,", "An invented example,")
    html = html.replace("Replay 1988-2026", "Replay · illustrative")
    for old, new in RESULT_LABELS:
        html = replace_once(html, re.escape(old), new)
    runtime = (APP / "public-demo.js").read_text(encoding="utf-8")
    html = replace_once(html, r"window.addEventListener\('popstate',route\);",
                        runtime+"\nwindow.addEventListener('popstate',route);")
    html = html.replace("const T=window.THYMOS,",
                        "const demoStorage={getItem:()=>null,setItem:()=>{},removeItem:()=>{},clear:()=>{}};\nconst T=window.THYMOS,")
    html = html.replace("M0=1988*12,MN=(2026-1988+1)*12", "M0=2008*12,MN=12*12")
    html = html.replace("Math.floor(i/12)+1988", "Math.floor(i/12)+2008")
    for forbidden in ("fetch(", "127.0.0.1", "localhost:", "localStorage", "sessionStorage", "/Users/"):
        if forbidden in html:
            raise ValueError("Public output still contains "+forbidden)
    return html


def prepare(output: Path) -> list[str]:
    output = output.resolve()
    if output == ROOT or ROOT in output.parents or output in ROOT.parents:
        raise ValueError("Stage into a new directory outside the repository")
    if output.exists():
        raise ValueError("Output already exists; choose a new staging directory")
    data, replay, groups = site_data()
    generated = {"index.html": public_html(), ".nojekyll": ""}
    for filename, name, payload in (
        ("data.js", "THYMOS", data), ("replay.js", "REPLAY", replay), ("groups.js", "GROUPS", groups)):
        generated[filename] = ("window."+name+" = "+
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+";\n")
    static = {"public-demo.css": APP / "public-demo.css",
              "logos/thymos-favicon.svg": APP / "logos" / "thymos-favicon.svg",
              "img/hemicycle.jpg": APP / "img" / "hemicycle.jpg"}
    if set(generated) | set(static) != ASSETS:
        raise ValueError("Unexpected release assets")
    output.mkdir(parents=True)
    for name, value in generated.items():
        (output / name).write_text(value, encoding="utf-8", newline="\n")
    for name, source in static.items():
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    print(json.dumps({"output": str(output), "assets": sorted(ASSETS), "data": "thymos/results aggregates; quotes, seats, replay and scenarios illustrative"}))
    return sorted(ASSETS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args().output)

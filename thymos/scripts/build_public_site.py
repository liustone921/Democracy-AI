"""Stage only Thymos and invented fixtures into a new directory outside the checkout.

Never import the research builders or read their ignored data.js/replay.js/groups.js.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "thymos" / "app"
SOURCE = "Invented demonstration fixture; no competition records or model predictions"
CHAMBERS = [
    ("assemblee", "Assemblée nationale", "Assemblée"), ("senat", "Sénat", "Sénat"),
    ("uk_commons", "House of Commons", "Commons"), ("us_congress", "US Congress", "Congress"),
    ("italia", "Camera dei deputati", "Camera"),
]
THEMES = "economy finance social immigration europe climate health institutions defense digital".split()
ASSETS = {"index.html", "data.js", "replay.js", "groups.js", "public-demo.css",
          "logos/thymos-favicon.svg", "img/hemicycle.jpg", ".nojekyll"}


def fixtures() -> tuple[dict, dict, dict]:
    """Pure synthetic data: no file, network, environment, model or database reads."""
    ids = [c[0] for c in CHAMBERS]
    data = {
        "public_demo": True, "model_version": "synthetic-demo (no model inference)",
        "chambers": [{"id": s, "name": n, "short": short} for s, n, short in CHAMBERS],
        "unit": "Illustrative tension index; invented values, not measured anger",
        **{k: {"source": SOURCE, "data": {}} for k in
           ("trends", "yearly", "oppeffect", "campglobal", "halflife")},
        "horizon": {"source": SOURCE, "data": []},
        "model": {"source": SOURCE, "agree": {}, "v1v3": {"V": .72, "A": .61},
                  "k4v3": {"V": .76, "A": .65},
                  "versions": [{"id": k, "label": k, "text": "Illustrative version", "shipped": k == "k4"}
                               for k in ("v1", "v3", "k4")],
                  "speech": {"id": "demo-only", "chambre": "assemblee", "date": "2014-06-01",
                             "text": "This invented example asks for a clear budget and an open debate.",
                             "V": .51, "A": .54, "V_k3": .49, "A_k3": .52}},
    }
    for i, s in enumerate(ids):
        slope = [.12, .04, -.03, .28, .16][i]
        summary = {"slope": slope, "ci": .08, "mean": 2.15, "n": 1200, "span": [2008, 2019]}
        data["trends"]["data"][s] = {"w": summary, "full": dict(summary)}
        data["yearly"]["data"][s] = [
            [y, round(2.02 + i*.06 + slope*(y-2008)/10 + .06*math.sin(y+i), 3), 100]
            for y in range(2008, 2020)]
        effect = [.26, .12, .08, .16, .02][i]
        data["oppeffect"]["data"][s] = {"eff": effect, "ic": .09, "n": 1200, "groupes": 3}
        data["campglobal"]["data"][s] = {
            "gouvernement": {"colere": 2., "ic": .09, "n": 600},
            "opposition": {"colere": 2.+effect, "ic": .09, "n": 600}}
        data["halflife"]["data"][s] = {"hl": .65, "ci": [.3, 1.1], "rho": .4, "n": 144}
        data["model"]["agree"][s] = {"V": .70-i*.03, "A": .64-i*.06, "V5": .76-i*.02, "A5": .70-i*.05}
        for j, theme in enumerate(THEMES):
            rise = (i+j) % 5 != 0
            data["horizon"]["data"].append({
                "w": "toute la période", "s": s, "theme": theme, "n": 120,
                "anger": round(.04*(j % 4+1)*(1 if rise else -1), 2),
                "anger_ci": .05, "anger_q": .02 if rise else .4,
                "att": round(.10*(j % 4+1)*(1 if rise else -1), 2),
                "att_ci": .08, "att_q": .02 if rise else .4, "att_mean": 10., "anger_mean": 2.15})
    semesters = []
    for i in range(8):
        gap = round(.03*math.sin(i) + (.24 if i >= 3 else .02), 3)
        semesters.append({"s": str(2021+i//2)+"S"+str(i % 2+1), "an": 2.1+gap,
                          "se": 2.1, "gap": gap, "ic": .1, "na": 100, "ns": 100})
    data["juin2022"] = {"source": SOURCE, "did": .24, "ci": .10, "slope_gap": [.01, .06],
                        "sem": semesters, "senat2024": {}}
    data["scenarios"] = {"source": SOURCE, "base_avant": 2., "repere_2017": [-.04, .09],
        "data": [
            {"id": "A_sans_majorite", "pt": [.08, .24, .40], "pct": [4, 12, 20], "hyp": "Invented example"},
            {"id": "B_majorite_retrouvee", "pt": [-.10, -.02, .06], "pct": [-5, -1, 3], "hyp": "Invented example"},
            {"id": "C_groupe_passe_opposition", "pt": [.12, .26, .40], "pct": [6, 13, 20], "hyp": "Invented example"}]}
    sentence = {"t": "This invented example calls for fair services, a clear budget and an open debate.",
                "g": 2.2, "d": "2014-06-01", "synthetic": True}
    for name, keys in (
        ("ex_year", [s+"|"+str(y) for s in ids for y in range(2008, 2020)]),
        ("ex_theme", [s+"|"+t for s in ids for t in THEMES]),
        ("ex_sem", [s+"|"+p["s"] for s in ids for p in semesters])):
        data[name] = {"source": SOURCE, "data": {k: [dict(sentence)] for k in keys}}
    replay = {"public_demo": True, "months0": "2008-01", "groups": [], "src": {}, "ch": {}}
    for i, s in enumerate(ids):
        replay["src"][s] = {"v_mean": .5, "v_sd": .1, "a_mean": .5, "a_sd": .1, "n": 1728}
        replay["ch"][s] = {}
        for month in range(2008*12, 2020*12):
            t = month-2008*12
            dots = bytes(v for q in range(36) for v in
                         (45+(q*17+t*3+i*11) % 165, 45+(q*13+t*5+i*7) % 165, 0))
            replay["ch"][s][str(t)] = [
                round(.5+.03*math.sin(t/9+i), 3), round(.5+.04*math.cos(t/11+i), 3),
                36, base64.b64encode(dots).decode("ascii")]
    groups = {"public_demo": True, "src": SOURCE, "data": {}, "sent": {}, "seats": {}, "order": {}}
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
    return data, replay, groups


def replace_once(text: str, pattern: str, replacement: str, flags: int = 0) -> str:
    text, n = re.subn(pattern, lambda _: replacement, text, flags=flags)
    if n != 1:
        raise ValueError("App structure changed: review public adaptation for " + pattern[:70])
    return text


def public_html() -> str:
    html = (APP / "app.html").read_text(encoding="utf-8")
    html = re.sub(r'<link[^>]+href="https://[^"]+"[^>]*>', "", html)
    head = (
        '<title>Thymos · Public demo</title>'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'self\'; '
        'script-src \'self\' \'unsafe-inline\'; style-src \'self\' \'unsafe-inline\'; '
        'img-src \'self\' data:; connect-src \'none\'; font-src \'self\'; '
        'object-src \'none\'; base-uri \'none\'; form-action \'none\'">'
        '<meta name="referrer" content="no-referrer">'
        '<link rel="icon" href="logos/thymos-favicon.svg" type="image/svg+xml">')
    html = html.replace("<title>Thymos</title>", head)
    html = html.replace("</head>", '<link rel="stylesheet" href="public-demo.css">\n</head>')
    banner = (
        '<aside class="public-banner" role="note"><strong>Synthetic demo</strong>'
        '<span>All figures, quotes, seats and scenarios are invented. Decisions are simulated; '
        'nothing is sent. No live predictions.</span>'
        '<a href="https://github.com/liustone921/Democracy-AI" rel="noopener noreferrer">'
        'Source &amp; local model</a></aside>')
    html = replace_once(html, r'<header class="bar">', banner+'\n<header class="bar">')
    html = replace_once(html, r"function screen8\(\).*?\nfunction hl", "function hl", re.S)
    html = replace_once(html, r"^async function score8\(\).*?$", "", re.M)
    html = replace_once(html, r"function measureCard\(\).*?\nfunction bindMeasure", "function bindMeasure", re.S)
    html = replace_once(html, r"async function measure\(\).*?\n/\* ---- Flag", "/* ---- Flag", re.S)
    html = replace_once(html, r"^const SRVCMD=.*?$", "", re.M)
    html = html.replace("localStorage", "demoStorage").replace("sessionStorage", "demoStorage")
    html = html.replace("Emmanuel", "Demo analyst").replace(">EM</button>", ">DA</button>")
    html = html.replace("A test speech,", "An invented example,")
    html = html.replace("Replay 1988-2026", "Replay 2008–2019 · synthetic")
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
    data, replay, groups = fixtures()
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
    print(json.dumps({"output": str(output), "assets": sorted(ASSETS), "data": "synthetic only"}))
    return sorted(ASSETS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args().output)

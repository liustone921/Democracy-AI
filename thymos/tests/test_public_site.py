"""Checks the public release: aggregate results only, no speech text, speech id or person name."""
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("public_site", ROOT / "thymos/scripts/build_public_site.py")
site = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(site)


PEOPLE = ("Macron", "Borne", "Attal", "Barnier", "Bayrou", "Hollande", "Sarkozy", "Mélenchon", "Le Pen", "Conte",
          "Draghi", "Berlusconi", "Prodi", "Monti", "Renzi", "Letta", "Gentiloni", "Meloni", "Johnson", "Cameron",
          "Blair", "Brown", "Corbyn", "Starmer", "Trump", "Biden", "Obama", "Pelosi", "Paty", "Emmanuel")


def stage(temp: str) -> Path:
    output = Path(temp) / "release"
    site.prepare(output)
    return output


class PublicSiteTests(unittest.TestCase):
    def test_build_reads_only_results_and_app_files(self):
        original, read = Path.read_text, []
        def audited_read(path, *args, **kwargs):
            read.append(Path(path).resolve())
            return original(path, *args, **kwargs)
        with tempfile.TemporaryDirectory() as temp, patch.object(Path, "read_text", audited_read):
            output = stage(temp)
            actual = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
        self.assertEqual(actual, site.ASSETS)
        allowed = (ROOT / "thymos" / "results", ROOT / "thymos" / "app")
        sources = [p for p in read if output not in p.parents]
        self.assertTrue(sources)
        for path in sources:
            self.assertTrue(any(a in path.parents for a in allowed), path)
            self.assertNotIn(path.name, ("data.js", "replay.js", "groups.js"))

    def test_release_carries_no_speech_text_id_or_person(self):
        with tempfile.TemporaryDirectory() as temp:
            output = stage(temp)
            html = (output / "index.html").read_text(encoding="utf-8")
            self.assertNotIn("Synthetic demo", html)
            for forbidden in ("connect-src 'none'",):
                self.assertIn(forbidden, html)
            for forbidden in ("fetch(", "127.0.0.1", "localStorage", "sessionStorage"):
                self.assertNotIn(forbidden, html)
            published = "".join((output / n).read_text(encoding="utf-8") for n in ("data.js", "replay.js", "groups.js"))
        for name in PEOPLE:
            self.assertNotRegex(published, r"\b" + name + r"\b")
        data, _, groups = site.site_data()
        quotes = [r for k in ("ex_year", "ex_theme", "ex_sem") for rows in data[k]["data"].values() for r in rows]
        quotes += [r for rows in groups["sent"].values() for r in rows] + [data["model"]["speech"]]
        self.assertTrue(all(r["synthetic"] and "invented example" in r["t" if "t" in r else "text"] for r in quotes))
        self.assertEqual(data["model"]["speech"]["id"], "example")

    def test_results_tables_hold_aggregates_only(self):
        for path in (ROOT / "thymos" / "results").glob("*.csv"):
            header = set(next(csv.reader(path.open(encoding="utf-8"))))
            self.assertFalse(header & {"id", "text", "clean_text", "speaker", "name", "member"}, path.name)
            body = path.read_text(encoding="utf-8")
            for name in PEOPLE:
                self.assertNotRegex(body, r"\b" + name + r"\b", path.name)

    def test_model_figures_come_from_the_results(self):
        data, _, _ = site.site_data()
        self.assertEqual([v["V"] for v in data["model"]["versions"] if v["shipped"]], [0.64])
        self.assertEqual([v["A"] for v in data["model"]["versions"] if v["shipped"]], [0.71])
        self.assertEqual(data["oppeffect"]["data"]["assemblee"]["eff"], 0.29)
        self.assertEqual(data["juin2022"]["did"], 1.45)
        self.assertEqual(len(data["horizon"]["data"]), 50)
        for chamber in data["chambers"]:
            series = data["yearly"]["data"][chamber["id"]]
            self.assertGreaterEqual(len(series), 10)
            self.assertTrue(all(0 < v < 30 for _, v, _ in series))
        for key in ("yearly", "trends", "oppeffect", "contagion", "horizon", "juin2022", "model"):
            self.assertIn("results", data[key]["source"])

    def test_staging_cannot_overwrite_sources_or_an_existing_directory(self):
        for path in (ROOT, ROOT / "thymos" / "dist", ROOT.parent):
            with self.assertRaises(ValueError):
                site.prepare(path)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                site.prepare(Path(temp))

    def test_build_is_repeatable(self):
        self.assertEqual(site.site_data(), site.site_data())

    def test_changed_scoring_implementation_requires_explicit_review(self):
        original = Path.read_text
        def changed(path, *args, **kwargs):
            text = original(path, *args, **kwargs)
            return text.replace("async function score8()", "async function newScore()") if path.name == "app.html" else text
        with patch.object(Path, "read_text", changed), self.assertRaises(ValueError):
            site.public_html()


if __name__ == "__main__":
    unittest.main()

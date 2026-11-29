"""Checks the public/private boundary without competition data or ML dependencies."""
import base64
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("public_site", ROOT / "thymos/scripts/build_public_site.py")
site = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(site)


class PublicSiteTests(unittest.TestCase):
    def test_private_exports_are_never_read_or_copied(self):
        original = Path.read_text
        def audited_read(path, *args, **kwargs):
            if path.name in ("data.js", "replay.js", "groups.js"):
                raise AssertionError("Attempted to read a private export")
            return original(path, *args, **kwargs)
        with tempfile.TemporaryDirectory() as temp, patch.object(Path, "read_text", audited_read):
            output = Path(temp) / "release"
            site.prepare(output)
            actual = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
            self.assertEqual(actual, site.ASSETS)
            html = (output / "index.html").read_text(encoding="utf-8")
            self.assertIn("Synthetic demo", html)
            self.assertIn("connect-src 'none'", html)
            self.assertNotIn("fetch(", html)
            self.assertNotIn("127.0.0.1", html)
            self.assertNotIn("localStorage", html)
            self.assertNotIn("sessionStorage", html)

    def test_staging_cannot_overwrite_sources_or_an_existing_directory(self):
        for path in (ROOT, ROOT / "thymos" / "dist", ROOT.parent):
            with self.assertRaises(ValueError):
                site.prepare(path)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                site.prepare(Path(temp))

    def test_schema_has_every_chamber_topic_and_replay_month(self):
        data, replay, groups = site.fixtures()
        self.assertTrue(data["public_demo"] and replay["public_demo"] and groups["public_demo"])
        self.assertEqual(len(data["horizon"]["data"]), 50)
        self.assertEqual({s["id"] for s in data["scenarios"]["data"]},
                         {"A_sans_majorite", "B_majorite_retrouvee", "C_groupe_passe_opposition"})
        for chamber in data["chambers"]:
            key = chamber["id"]
            self.assertEqual([r[0] for r in data["yearly"]["data"][key]], list(range(2008, 2020)))
            self.assertEqual(set(replay["ch"][key]), {str(i) for i in range(144)})
            for row in replay["ch"][key].values():
                self.assertEqual(len(base64.b64decode(row[3])) % 3, 0)
                self.assertTrue(0 <= row[0] <= 1 and 0 <= row[1] <= 1)
        self.assertIn("2020", groups["seats"]["italia"])
        self.assertIn("2011", groups["seats"]["assemblee"])

    def test_fixtures_are_repeatable_and_quotes_are_invented(self):
        self.assertEqual(site.fixtures(), site.fixtures())
        data, _, groups = site.fixtures()
        for name in ("ex_year", "ex_theme", "ex_sem"):
            for rows in data[name]["data"].values():
                self.assertTrue(all(r["synthetic"] and "invented example" in r["t"] for r in rows))
        self.assertTrue(all(r["synthetic"] for rows in groups["sent"].values() for r in rows))

    def test_changed_scoring_implementation_requires_explicit_review(self):
        original = Path.read_text
        def changed(path, *args, **kwargs):
            text = original(path, *args, **kwargs)
            return text.replace("async function score8()", "async function newScore()") if path.name == "app.html" else text
        with patch.object(Path, "read_text", changed), self.assertRaises(ValueError):
            site.public_html()


if __name__ == "__main__":
    unittest.main()

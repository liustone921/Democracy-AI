"""Regression checks of the publication boundary; no competition data is read."""

import importlib.util
from pathlib import Path
import shutil
import re
import tempfile
import unittest


WEB = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("public_site", WEB / "scripts/prepare_public_site.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="beyond-congress-publication-")
        self.root = Path(self.temp.name)
        self.web = self.root / "repository/web"
        shutil.copytree(WEB / "dist", self.web / "dist")
        shutil.copyfile(WEB / "publication.json", self.web / "publication.json")

    def tearDown(self):
        self.temp.cleanup()

    def test_valid_artifact_excludes_preserved_legacy_and_private_files(self):
        legacy = self.web.parent / "hickathon-eda.html"
        legacy.write_text("legacy fixture remains", encoding="utf-8")
        private = self.web.parent / "data"
        private.mkdir()
        (private / "private.csv").write_text("synthetic test fixture", encoding="utf-8")
        output = self.root / "artifact"
        result = gate.prepare(output, self.web)
        self.assertEqual(set(result), set(gate.ASSETS))
        self.assertEqual({p.name for p in output.iterdir()}, set(gate.ASSETS))
        self.assertEqual(legacy.read_text(encoding="utf-8"), "legacy fixture remains")

    def test_unexpected_export_blocks_publication(self):
        (self.web / "dist/accidental.csv").write_text("synthetic fixture", encoding="utf-8")
        with self.assertRaises(gate.PublicationError):
            gate.validate_public_source(self.web)

    def test_relabelled_data_cannot_bypass_fingerprint(self):
        p = self.web / "dist/data.js"
        p.write_text(p.read_text(encoding="utf-8") + "\n// data changed, still labelled demo\n", encoding="utf-8")
        with self.assertRaises(gate.PublicationError):
            gate.validate_public_source(self.web)

    def test_file_picker_blocks_publication(self):
        p = self.web / "dist/index.html"
        p.write_text(p.read_text(encoding="utf-8") + '<input type="file">', encoding="utf-8")
        with self.assertRaises(gate.PublicationError):
            gate.validate_public_source(self.web)

    def test_networking_blocks_publication(self):
        p = self.web / "dist/app.js"
        p.write_text(p.read_text(encoding="utf-8") + '\nfetch("/private-data");', encoding="utf-8")
        with self.assertRaises(gate.PublicationError):
            gate.validate_public_source(self.web)

    def test_missing_content_policy_blocks_publication(self):
        p = self.web / "dist/index.html"
        p.write_text(p.read_text(encoding="utf-8").replace("connect-src 'none'", "connect-src https:"), encoding="utf-8")
        with self.assertRaises(gate.PublicationError):
            gate.validate_public_source(self.web)

    def test_link_to_legacy_report_blocks_site_packaging(self):
        p = self.web / "dist/index.html"
        p.write_text(p.read_text(encoding="utf-8") + '<a href="../../hickathon-eda.html">legacy</a>', encoding="utf-8")
        with self.assertRaises(gate.PublicationError):
            gate.validate_public_source(self.web)

    def test_existing_artifact_is_not_overwritten_or_deleted(self):
        output = self.root / "artifact"
        output.mkdir()
        sentinel = output / "do-not-remove.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with self.assertRaises(gate.PublicationError):
            gate.prepare(output, self.web)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_packaging_inside_repository_is_rejected(self):
        with self.assertRaises(gate.PublicationError):
            gate.prepare(self.web / "public-output", self.web)

    def test_windows_line_endings_preserve_reviewed_fingerprint(self):
        p = self.web / "dist/data.js"
        p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        self.assertEqual(len(gate.validate_public_source(self.web)), 8)

    def test_application_dom_references_remain_available(self):
        page = gate.PublicHTML()
        page.feed((self.web / "dist/index.html").read_text(encoding="utf-8"))
        app = (self.web / "dist/app.js").read_text(encoding="utf-8")
        references = set(re.findall(r"\$\('([^']+)'\)", app))
        self.assertTrue(references)
        self.assertEqual(references - page.ids, set())


if __name__ == "__main__":
    unittest.main()

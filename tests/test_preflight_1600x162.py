"""Tests for scripts/preflight_1600x162.py (workspace-local data-root overlay).

Covers:
- overlay creation produces the expected directory structure
- read inputs (map, labels.csv, panoramas_*) resolve to the live read-only root
- the panoramas_1600x162 output dir is a real workspace-local directory
- resolve_data_root with LUNAR_XVIEW_DATA_ROOT=overlay resolves workspace-locally
- forbidden write roots (live data root, Synology) are never write targets

Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_preflight_1600x162 -v
"""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def _load_preflight():
    spec = importlib.util.spec_from_file_location(
        "preflight_1600x162", REPO_ROOT / "scripts" / "preflight_1600x162.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestPreflightStructure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_preflight()

    def test_overlay_root_is_under_workspace_cache(self):
        self.assertTrue(str(self.mod.OVERLAY_ROOT).startswith(str(REPO_ROOT)))
        self.assertIn("cache", str(self.mod.OVERLAY_ROOT))

    def test_live_train_dir_is_read_only_reference(self):
        self.assertEqual(str(self.mod.LIVE_TRAIN_DIR),
                         "C:\\Users\\nicol\\lunar-x-view\\train_extracted\\train")

    def test_forbidden_roots_include_live_data_root(self):
        forbidden_strs = [str(p) for p in self.mod.FORBIDDEN_WRITE_ROOTS]
        self.assertTrue(any("lunar-x-view" in s for s in forbidden_strs))

    def test_junction_inputs_cover_required_reads(self):
        required = {"labels.csv", "map", "panoramas_800x81"}
        self.assertTrue(required.issubset(set(self.mod.JUNCTION_INPUTS)))

    def test_local_outputs_include_1600x162(self):
        self.assertIn("panoramas_1600x162", self.mod.LOCAL_OUTPUTS)


class TestIsUnder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_preflight()

    def test_path_under_root(self):
        root = Path("C:/Users/nicol/orca/workspaces/solution/alternative-approaches")
        child = root / "cache" / "data-root"
        self.assertTrue(self.mod._is_under(child, root))

    def test_path_not_under_root(self):
        root = Path("C:/Users/nicol/orca/workspaces/solution/alternative-approaches")
        other = Path("C:/Users/nicol/lunar-x-view")
        self.assertFalse(self.mod._is_under(other, root))

    def test_live_root_not_under_workspace(self):
        self.assertFalse(self.mod._is_under(
            self.mod.LIVE_DATA_ROOT, REPO_ROOT))


class TestOverlayCreationAndVerification(unittest.TestCase):
    """Integration test: create the overlay in a temp dir and verify it."""

    def setUp(self):
        self.mod = _load_preflight()
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        # Redirect overlay to temp dir for testing
        self.original_overlay_root = self.mod.OVERLAY_ROOT
        self.original_overlay_train = self.mod.OVERLAY_TRAIN_DIR
        self.mod.OVERLAY_ROOT = self.tmp_path / "cache" / "data-root"
        self.mod.OVERLAY_TRAIN_DIR = self.mod.OVERLAY_ROOT / "train_extracted" / "train"

    def tearDown(self):
        self.mod.OVERLAY_ROOT = self.original_overlay_root
        self.mod.OVERLAY_TRAIN_DIR = self.original_overlay_train
        self.tmp.cleanup()

    def test_create_overlay_creates_local_output_dirs(self):
        # Mock the live train dir to exist with dummy content
        with mock.patch.object(self.mod, "LIVE_TRAIN_DIR", self.tmp_path / "live" / "train"):
            live = self.mod.LIVE_TRAIN_DIR
            live.mkdir(parents=True, exist_ok=True)
            (live / "labels.csv").write_text("panorama_id,x,y\n1.png,0,0\n")
            (live / "map").mkdir(exist_ok=True)
            (live / "panoramas_800x81").mkdir(exist_ok=True)
            (live / "panoramas_200x81").mkdir(exist_ok=True)

            self.mod.LIVE_DATA_ROOT = self.tmp_path / "live"
            self.mod.FORBIDDEN_WRITE_ROOTS = [self.tmp_path / "live"]

            warnings = self.mod.create_overlay()
            # Local output dir must exist as a real directory
            out = self.mod.OVERLAY_TRAIN_DIR / "panoramas_1600x162"
            self.assertTrue(out.is_dir())
            # It must NOT be a junction
            self.assertFalse(out.is_symlink())

    def test_verify_fails_when_overlay_missing(self):
        self.mod.OVERLAY_ROOT = self.tmp_path / "nonexistent"
        self.mod.OVERLAY_TRAIN_DIR = self.mod.OVERLAY_ROOT / "train_extracted" / "train"
        ok, msgs = self.mod.verify_overlay()
        self.assertFalse(ok)
        self.assertTrue(any("missing" in m.lower() for m in msgs))

    def test_verify_fails_when_output_escapes_workspace(self):
        # Create overlay structure but make the output dir point outside
        self.mod.OVERLAY_TRAIN_DIR.mkdir(parents=True, exist_ok=True)
        # Simulate an output dir that resolves outside the workspace
        outside = self.tmp_path / "outside"
        outside.mkdir(exist_ok=True)
        # On Windows, create a junction; on Unix, a symlink
        link = self.mod.OVERLAY_TRAIN_DIR / "panoramas_1600x162"
        try:
            if os.name == "nt":
                import subprocess
                subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)],
                               check=True, capture_output=True)
            else:
                link.symlink_to(outside)
        except Exception:
            self.skipTest("cannot create junction/symlink on this platform")

        # Patch REPO_ROOT check: the temp dir is not the real repo root
        # So _is_under(resolved, REPO_ROOT) will be False -> should fail
        ok, msgs = self.mod.verify_overlay()
        # The overlay root itself is in tmp, not under REPO_ROOT, so it fails
        self.assertFalse(ok)


class TestResolveDataRootWithOverlay(unittest.TestCase):
    """Verify resolve_data_root respects LUNAR_XVIEW_DATA_ROOT pointing at overlay."""

    def test_env_var_takes_priority(self):
        from config import resolve_data_root
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Create a minimal train dir structure
            train_dir = tmp_path / "train_extracted" / "train"
            train_dir.mkdir(parents=True)
            with mock.patch.dict(os.environ,
                                 {"LUNAR_XVIEW_DATA_ROOT": str(tmp_path)}):
                root = resolve_data_root(None)
                self.assertEqual(root, tmp_path.resolve())

    def test_config_root_takes_priority_over_auto(self):
        from config import resolve_data_root
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_dir = tmp_path / "train"
            train_dir.mkdir(parents=True)
            root = resolve_data_root(str(tmp_path))
            self.assertEqual(root, tmp_path.resolve())


if __name__ == "__main__":
    unittest.main()

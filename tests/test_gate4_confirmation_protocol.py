"""Regression tests for the Gate-4 seed-123 confirmation protocol documentation.

The independent re-review (re-review-1600x162-findings.md, Issue A — BLOCKER)
found that the execution doc's Gate-4 command:

    python scripts/train.py --config configs/newmodel_resnet18_infonce_1600x162.yaml seed=123

is MISLEADING: it retrains from scratch for 30 epochs with a different seed AND
a different train/val split (spatial_block_split uses cfg.seed), producing a
NEW model — not a held-out confirmation of the existing seed-42 BEST checkpoint.

The genuine protocol (from docs/newmodel-ema-confirmation-results.md Part A):
  1. Take the seed-42 run's BEST checkpoint (already exists after Gate-4 training)
  2. Materialize PR #10 tooling into gitignored cache/pr10/ via git-show
     (scripts/materialize_pr10_tooling.py)
  3. Run cache/pr10/extract_frozen.py --checkpoint <best.ckpt> --confirmation-seed 123
     → frozen embeddings on the seed-123 spatial holdout (0 overlap with val split)
  4. Run cache/pr10/readout_baselines.py on the frozen confirmation embeddings

These tests enforce:
- The execution doc does NOT contain the old retrain-as-confirmation command
- The doc references the correct extract_frozen.py --confirmation-seed protocol
- The doc references the PR #10 tooling materialization step
- The doc requires evaluating the BEST checkpoint (not retraining)
- scripts/materialize_pr10_tooling.py exists and references the correct PR #10 files
- scripts/readout_baselines.py is committed (not only in gitignored cache/)
- The confirmation uses --confirmation-seed 123 (not a training seed override)

Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_gate4_confirmation_protocol -v
"""

import importlib.util
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOC_PATH = REPO_ROOT / "docs" / "newmodel-1600x162-execution.md"
CONFIRMATION_REF = REPO_ROOT / "docs" / "newmodel-ema-confirmation-results.md"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestDocRejectsOldRetrainCommand(unittest.TestCase):
    """The execution doc must NOT present `train.py ... seed=123` as confirmation."""

    @classmethod
    def setUpClass(cls):
        cls.doc = DOC_PATH.read_text(encoding="utf-8")

    def test_no_train_py_seed_123_as_confirmation(self):
        """Must not contain 'train.py' + 'seed=123' presented as the confirmation command."""
        # Find any line containing both train.py and seed=123
        for i, line in enumerate(self.doc.splitlines(), 1):
            if "train.py" in line and "seed=123" in line:
                # Allow only if the line explicitly says NOT to do this
                line_lower = line.lower()
                if not any(neg in line_lower for neg in
                           ["not ", "never", "do not", "don't", "wrong", "misleading",
                            "removed", "reject", "incorrect", "old ", "previously"]):
                    self.fail(
                        f"Line {i} presents `train.py ... seed=123` without a negation: "
                        f"{line.strip()!r}")

    def test_no_bare_seed_123_retrain_in_gate4(self):
        """The Gate-4 section must not contain a bare `seed=123` train.py invocation."""
        # Extract the Gate 4 section
        lines = self.doc.splitlines()
        in_gate4 = False
        gate4_lines = []
        for line in lines:
            if re.match(r"^#+\s*Gate 4", line, re.IGNORECASE):
                in_gate4 = True
            elif in_gate4 and re.match(r"^#+\s*Gate 5|^#+\s*Cache build|^---", line):
                break
            elif in_gate4:
                gate4_lines.append(line)
        gate4_text = "\n".join(gate4_lines)
        # Must not contain a train.py command with seed=123 override
        for line in gate4_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("python") and "train.py" in stripped and "seed=123" in stripped:
                self.fail(
                    f"Gate 4 contains a retrain command with seed=123: {stripped!r}")


class TestDocReferencesCorrectProtocol(unittest.TestCase):
    """The doc must reference the genuine confirmation protocol."""

    @classmethod
    def setUpClass(cls):
        cls.doc = DOC_PATH.read_text(encoding="utf-8")

    def test_references_extract_frozen_py(self):
        self.assertIn("extract_frozen.py", self.doc,
                      "Doc must reference extract_frozen.py for confirmation")

    def test_references_confirmation_seed_123(self):
        self.assertIn("--confirmation-seed 123", self.doc,
                      "Doc must reference --confirmation-seed 123")

    def test_references_readout_baselines_py(self):
        self.assertIn("readout_baselines.py", self.doc,
                      "Doc must reference readout_baselines.py for read-outs")

    def test_references_materialize_pr10_tooling(self):
        self.assertIn("materialize_pr10_tooling", self.doc,
                      "Doc must reference the PR #10 tooling materialization script")

    def test_references_best_checkpoint(self):
        """Doc must say the confirmation evaluates the BEST checkpoint."""
        doc_lower = self.doc.lower()
        self.assertIn("best", doc_lower,
                      "Doc must reference the BEST checkpoint for confirmation")

    def test_references_git_show_materialization(self):
        """Doc must document the git-show materialization approach."""
        self.assertIn("git show", self.doc,
                      "Doc must document the git-show materialization approach")

    def test_states_no_retrain_for_confirmation(self):
        """Doc must explicitly state the confirmation does NOT retrain."""
        doc_lower = self.doc.lower()
        has_no_retrain = any(phrase in doc_lower for phrase in [
            "not retrain", "no retrain", "without retraining", "does not retrain",
            "not a retrain", "no retraining", "without re-training",
            "evaluates the existing", "evaluate the existing",
        ])
        self.assertTrue(has_no_retrain,
                        "Doc must explicitly state the confirmation does NOT retrain")

    def test_states_spatial_holdout(self):
        """Doc must mention the seed-123 spatial holdout."""
        doc_lower = self.doc.lower()
        self.assertTrue(
            "holdout" in doc_lower or "hold-out" in doc_lower or "held-out" in doc_lower,
            "Doc must mention the seed-123 spatial holdout")


class TestMaterializeScriptExists(unittest.TestCase):
    """scripts/materialize_pr10_tooling.py must exist and reference correct files."""

    @classmethod
    def setUpClass(cls):
        cls.script_path = REPO_ROOT / "scripts" / "materialize_pr10_tooling.py"
        cls.src = cls.script_path.read_text(encoding="utf-8")

    def test_script_exists(self):
        self.assertTrue(self.script_path.exists(),
                        "scripts/materialize_pr10_tooling.py must exist")

    def test_references_pr10_ref(self):
        self.assertIn("origin/Nicola17/alternative-approaches", self.src,
                      "Must reference the PR #10 branch")

    def test_references_extract_frozen(self):
        self.assertIn("extract_frozen.py", self.src)

    def test_references_readout_optimizer(self):
        self.assertIn("readout_optimizer.py", self.src)

    def test_references_git_show(self):
        self.assertIn("git show", self.src)

    def test_references_cache_pr10_output(self):
        self.assertIn("cache", self.src)
        self.assertIn("pr10", self.src)

    def test_script_loads(self):
        mod = _load_script("materialize_pr10_tooling")
        self.assertTrue(hasattr(mod, "materialize"))
        self.assertTrue(hasattr(mod, "PR10_FILES"))
        self.assertIn("prototypes/extract_frozen.py", mod.PR10_FILES)
        self.assertIn("prototypes/readout_optimizer.py", mod.PR10_FILES)


class TestReadoutBaselinesCommitted(unittest.TestCase):
    """scripts/readout_baselines.py must be committed (not only in gitignored cache/)."""

    def test_script_exists_in_scripts(self):
        path = REPO_ROOT / "scripts" / "readout_baselines.py"
        self.assertTrue(path.exists(),
                        "scripts/readout_baselines.py must exist (committed to repo)")

    def test_script_references_readout_optimizer(self):
        src = (REPO_ROOT / "scripts" / "readout_baselines.py").read_text(encoding="utf-8")
        self.assertIn("readout_optimizer", src)


class TestExtractFrozenHasConfirmationSeed(unittest.TestCase):
    """The materialized extract_frozen.py must support --confirmation-seed."""

    def test_pr10_extract_frozen_has_confirmation_seed_arg(self):
        """Verify via git show that the PR #10 extract_frozen.py has --confirmation-seed."""
        import subprocess
        result = subprocess.run(
            ["git", "show",
             "origin/Nicola17/alternative-approaches:prototypes/extract_frozen.py"],
            capture_output=True, text=True, cwd=REPO_ROOT, timeout=30)
        self.assertEqual(result.returncode, 0,
                         "git show of PR #10 extract_frozen.py must succeed")
        self.assertIn("--confirmation-seed", result.stdout,
                      "PR #10 extract_frozen.py must have --confirmation-seed argument")
        self.assertIn("123", result.stdout,
                      "PR #10 extract_frozen.py must default confirmation-seed to 123")


class TestConfirmationReferenceDoc(unittest.TestCase):
    """Cross-check against the executed 800x81 confirmation doc."""

    @classmethod
    def setUpClass(cls):
        cls.ref = CONFIRMATION_REF.read_text(encoding="utf-8")

    def test_reference_doc_uses_extract_frozen(self):
        """The reference doc (executed Part A) uses extract_frozen.py — sanity check."""
        self.assertIn("extract_frozen.py", self.ref)

    def test_reference_doc_uses_confirmation_seed_123(self):
        self.assertIn("--confirmation-seed 123", self.ref)

    def test_reference_doc_materialized_via_git_show(self):
        self.assertIn("git show", self.ref)

    def test_reference_doc_no_retrain(self):
        """The reference doc's confirmation did NOT retrain — it used the BEST checkpoint."""
        self.assertIn("best-epoch=11.ckpt", self.ref)


class TestRamGuardReferencedInDoc(unittest.TestCase):
    """The execution doc must reference ram_guard.py for all full runs."""

    @classmethod
    def setUpClass(cls):
        cls.doc = DOC_PATH.read_text(encoding="utf-8")

    def test_references_ram_guard(self):
        self.assertIn("ram_guard.py", self.doc,
                      "Doc must reference scripts/ram_guard.py for enforceable RAM safety")

    def test_references_num_workers_0(self):
        self.assertIn("num_workers=0", self.doc,
                      "Doc must include data.num_workers=0 override for full runs")


class TestGpuSmokeReferencedInDoc(unittest.TestCase):
    """The execution doc must reference the executable GPU smoke script for Gate 1."""

    @classmethod
    def setUpClass(cls):
        cls.doc = DOC_PATH.read_text(encoding="utf-8")

    def test_references_gpu_memory_smoke(self):
        self.assertIn("gpu_memory_smoke_1600x162.py", self.doc,
                      "Doc must reference the executable Gate-1 GPU smoke script")

    def test_gate1_not_comments_only(self):
        """Gate 1 section must contain an actual command, not just comments."""
        lines = self.doc.splitlines()
        in_gate1 = False
        gate1_lines = []
        for line in lines:
            if re.match(r"^#+\s*Gate 1", line, re.IGNORECASE):
                in_gate1 = True
            elif in_gate1 and re.match(r"^#+\s*Gate 2", line, re.IGNORECASE):
                break
            elif in_gate1:
                gate1_lines.append(line)
        gate1_text = "\n".join(gate1_lines)
        # Must contain a python invocation (not just # comments)
        has_python_cmd = any(
            line.strip().startswith("python") and "gpu_memory_smoke" in line
            for line in gate1_text.splitlines())
        self.assertTrue(has_python_cmd,
                        "Gate 1 must contain an executable python command, not just comments")


if __name__ == "__main__":
    unittest.main()

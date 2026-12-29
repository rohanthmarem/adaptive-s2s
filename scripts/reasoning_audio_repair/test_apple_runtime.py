import sys
import tempfile
import unittest
from pathlib import Path

from . import apple_runtime
from .common import Rejected
from .guard import git_blob


class ResolverTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.previous = list(sys.path)
        self.addCleanup(self.restore)

    def restore(self):
        sys.path[:] = self.previous

    def package(self, root, name="slim_fixture"):
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "__init__.py").write_text("raise AssertionError()\n")
        module = folder / "model.py"
        module.write_text("raise AssertionError()\n")
        return module

    def test_resolution_never_imports_a_package(self):
        target = self.package(self.base)
        with apple_runtime.appended([self.base], [], {"slim_fixture.model": target}):
            self.assertEqual(apple_runtime.origin("slim_fixture.model"), target)
            self.assertNotIn("slim_fixture", sys.modules)
        self.assertEqual(sys.path, self.previous)

    def test_missing_package_cannot_trigger_global_submodule_search(self):
        self.assertIsNone(apple_runtime.origin("slim_fixture.json", [str(self.base)]))

    def test_namespace_dependency_keeps_origin_and_version(self):
        environment = self.base / "environment"
        dep = self.package(environment, "local_dependency")
        (dep.parent / "__init__.py").unlink()
        details = environment / "local_dependency-0.1.dist-info"
        details.mkdir()
        (details / "METADATA").write_text("Name: local-dependency\nVersion: 0.1\n")
        sys.path.insert(0, str(environment))
        with apple_runtime.appended([self.base], ["local_dependency.model"], {}):
            self.assertEqual(apple_runtime.origin("local_dependency.model"), dep)
            apple_runtime.distributions(environment, {"local-dependency": "0.1"})
            with self.assertRaisesRegex(Rejected, "runtime_version"):
                apple_runtime.distributions(environment, {"local-dependency": "0.2"})

    def test_preexisting_conflict_fails_closed(self):
        target = self.package(self.base)
        existing = self.base / "existing"
        self.package(existing)
        sys.path.insert(0, str(existing))
        with self.assertRaisesRegex(Rejected, "runtime_origin"):
            with apple_runtime.appended([self.base], [], {"slim_fixture.model": target}):
                self.fail()
        self.assertEqual(sys.path, [str(existing), *self.previous])

    def test_reject_resolving_missing_protected_package(self):
        self.package(self.base, "local_dependency")
        with self.assertRaisesRegex(Rejected, "dependency_changed"):
            with apple_runtime.appended([self.base], ["local_dependency"], {}):
                self.fail()
        self.assertEqual(sys.path, self.previous)

    def test_symlink_rejected(self):
        target = self.package(self.base)
        alias = self.base / "linked"
        alias.symlink_to(target.parent, target_is_directory=True)
        with self.assertRaisesRegex(Rejected, "runtime_root"):
            with apple_runtime.appended([alias], [], {}):
                self.fail()

    def test_static_source_pin_detects_drift(self):
        target = self.package(self.base)
        expected = git_blob(target)
        apple_runtime.source(target, expected)
        target.write_bytes(b"")
        with self.assertRaisesRegex(Rejected, "runtime_pin"):
            apple_runtime.source(target, expected)

    def test_runtime_failure_restores_search_path(self):
        with self.assertRaisesRegex(RuntimeError, "synthetic"):
            with apple_runtime.appended([self.base], [], {}):
                raise RuntimeError("synthetic")
        self.assertEqual(sys.path, self.previous)


if __name__ == "__main__":
    unittest.main()

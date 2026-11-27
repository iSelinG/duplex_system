import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "src" / "duplex_system"


class ArchitectureBoundaryTest(unittest.TestCase):
    def test_domain_does_not_import_upper_layers(self) -> None:
        forbidden = {"application", "components", "infrastructure", "transport"}
        for path in (ROOT / "domain").glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(any(part in forbidden for part in node.module.split(".")), f"{path}: {node.module}")

    def test_components_do_not_import_application_or_transport(self) -> None:
        forbidden = {"application", "transport", "infrastructure"}
        for path in (ROOT / "components").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(any(part in forbidden for part in node.module.split(".")), f"{path}: {node.module}")

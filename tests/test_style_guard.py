"""AST style guard verifying clean descriptive variable names across the codebase."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


def find_single_letter_identifiers(python_file: Path) -> list[tuple[int, str]]:
    """Return (line_number, name) for any single-letter or '_' variable binding."""
    source_text = python_file.read_text(encoding="utf-8")
    syntax_tree = ast.parse(source_text, filename=str(python_file))
    violations: list[tuple[int, str]] = []

    for node in ast.walk(syntax_tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if len(node.id) == 1:
                violations.append((node.lineno, node.id))
        elif isinstance(node, ast.arg):
            if len(node.arg) == 1:
                violations.append((node.lineno, node.arg))
        elif isinstance(node, ast.ExceptHandler) and node.name is not None:
            if len(node.name) == 1:
                violations.append((node.lineno, node.name))
        elif isinstance(node, ast.alias):
            bound_name = node.asname if node.asname is not None else ""
            if len(bound_name) == 1:
                violations.append((node.lineno, bound_name))

    return violations


class StyleGuardTests(unittest.TestCase):
    """Verify no single-letter variables or '_' throwaways exist in Python sources."""

    def test_no_single_letter_or_underscore_identifiers(self) -> None:
        project_root = Path(__file__).resolve().parent.parent
        python_files = sorted(
            list((project_root / "backend").rglob("*.py"))
            + list((project_root / "tests").rglob("*.py"))
        )
        self.assertGreater(len(python_files), 0)

        all_violations: list[str] = []
        for python_file in python_files:
            file_violations = find_single_letter_identifiers(python_file)
            for line_number, identifier in file_violations:
                relative_path = python_file.relative_to(project_root)
                all_violations.append(
                    f"{relative_path}:{line_number} -> '{identifier}'"
                )

        self.assertEqual(
            all_violations,
            [],
            msg="Single-letter or '_' identifiers found:\n" + "\n".join(all_violations),
        )


if __name__ == "__main__":
    unittest.main()

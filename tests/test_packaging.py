"""The installed package must contain everything the source tree has."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "airone"
SOURCES = sorted(PACKAGE.rglob("*.py"))

# import name -> name on PyPI, where the two differ
DISTRIBUTION = {"PIL": "pillow"}
# only needed for the optional neural codecs, imported lazily
OPTIONAL = {"torch", "torchvision", "onnx", "onnxruntime"}


def _declared_dependencies() -> set:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    block = re.search(r"^dependencies = \[(.*?)^\]", text, re.S | re.M).group(1)
    return {re.split(r"[<>=!~\[; ]", dep)[0].lower() for dep in re.findall(r'"([^"]+)"', block)}


def _top_level_imports() -> set:
    names = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names.add(node.module.split(".")[0])
    return names


def test_every_code_folder_is_a_package():
    folders = {source.parent for source in SOURCES}
    missing = sorted(str(f.relative_to(ROOT)) for f in folders if not (f / "__init__.py").exists())
    assert missing == []


def test_third_party_imports_are_declared():
    import sys

    stdlib = getattr(sys, "stdlib_module_names", None)
    if stdlib is None:  # Python 3.9
        import pytest

        pytest.skip("needs sys.stdlib_module_names (Python 3.10+)")
    third_party = _top_level_imports() - set(stdlib) - OPTIONAL - {"airone"}
    needed = {DISTRIBUTION.get(name, name).lower() for name in third_party}
    assert needed - _declared_dependencies() == set()


def test_no_message_points_to_unowned_pypi_name():
    offenders = [
        str(s.relative_to(ROOT)) for s in SOURCES
        if re.search(r"pip install airone", s.read_text(encoding="utf-8"))
    ]
    assert offenders == []

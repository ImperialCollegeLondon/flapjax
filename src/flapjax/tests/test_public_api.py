import ast
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
LAZY_INITS = sorted(
    p for p in PACKAGE_ROOT.rglob("__init__.py") if "_EXPORTS" in p.read_text()
)


def _module_name(path: Path) -> str:
    return ".".join(path.relative_to(PACKAGE_ROOT.parent).parts[:-1])


def _parse_tables(path: Path) -> tuple[set[str], dict[str, str], list[str]]:
    tree = ast.parse(path.read_text())
    type_checking: set[str] = set()
    exports: dict[str, str] = {}
    dunder_all: list[str] = []

    for node in ast.walk(tree):
        if (
                isinstance(node, ast.If)
                and getattr(node.test, "id", None) == "TYPE_CHECKING"
        ):
            for sub in ast.walk(node):
                if isinstance(sub, ast.ImportFrom):
                    type_checking.update(a.asname or a.name for a in sub.names)
        elif (
                isinstance(node, ast.AnnAssign)
                and getattr(node.target, "id", None) == "_EXPORTS"
        ):
            exports = ast.literal_eval(node.value)
        elif (
                isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", None) == "__all__"
        ):
            dunder_all = ast.literal_eval(node.value)

    return type_checking, exports, dunder_all


class TestPublicAPI:
    r"""
    Guards the hand-maintained lazy export tables in each package ``__init__``. Every public
    name is written three times (``TYPE_CHECKING`` import, ``_EXPORTS``, ``__all__``) and
    nothing else keeps them in step.
    """

    @staticmethod
    @pytest.mark.parametrize("path", LAZY_INITS, ids=_module_name)
    def test_export_tables_agree(path: Path):
        type_checking, exports, dunder_all = _parse_tables(path)

        assert exports, f"no _EXPORTS table parsed from {path}"
        assert set(exports) == set(dunder_all)
        assert set(exports) == type_checking
        assert len(dunder_all) == len(set(dunder_all))

    @staticmethod
    @pytest.mark.parametrize("path", LAZY_INITS, ids=_module_name)
    def test_every_export_resolves(path: Path):
        _, exports, _ = _parse_tables(path)
        module = import_module(_module_name(path))

        for name, source in exports.items():
            assert getattr(module, name) is getattr(import_module(source), name)

    @staticmethod
    @pytest.mark.parametrize("path", LAZY_INITS, ids=_module_name)
    def test_unknown_attribute_raises(path: Path):
        module = import_module(_module_name(path))

        with pytest.raises(AttributeError):
            _ = module.not_a_real_export

    @staticmethod
    def test_entry_points_do_not_load_vtk():
        code = (
            "import sys, flapjax as fj\n"
            "fj.UVLM, fj.BeamStructure, fj.CoupledAeroelastic, fj.stability_adjoint\n"
            "assert 'vtk' not in sys.modules\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr

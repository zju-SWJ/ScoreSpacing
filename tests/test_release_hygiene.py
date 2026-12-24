#!/usr/bin/env python3
"""Pure-stdlib static, dependency, README-argparse, leakage, and isolated-install checks for ScoreSpacing.

Runs without PyTorch so release hygiene can be verified on any Python 3.10+ machine,
and runs automatically as part of CI / repository gates.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

CODE_DIR = Path(__file__).resolve().parents[1]

IMPORT_TO_DIST: dict[str, str] = {
    "PIL": "pillow",
    "datasets": "datasets",
    "einops": "einops",
    "numpy": "numpy",
    "pyarrow": "pyarrow",
    "pytest": "pytest",
    "qwen_vl_utils": "qwen-vl-utils",
    "sentencepiece": "sentencepiece",
    "tiktoken": "tiktoken",
    "timm": "timm",
    "torch": "torch",
    "torchvision": "torchvision",
    "tqdm": "tqdm",
    "transformers": "transformers",
    "triton": "triton",
    "xgrammar": "xgrammar",
}

# Optional runtime-only imports that must only appear inside functions or try/except blocks.
OPTIONAL_IMPORTS: frozenset[str] = frozenset({"triton"})
# Python 3.11+ stdlib modules that must stay version-guarded when requires-python >= 3.10.
VERSION_GATED_STDLIB: frozenset[str] = frozenset({"tomllib"})

# Generic open-source hygiene patterns (constructed without embedding literal personal paths).
_HOME_PREFIX = "/" + "(?:Users|home|root)" + "/[A-Za-z0-9_.-]+"
FORBIDDEN_LEAK_RE = re.compile(
    _HOME_PREFIX + r"|[A-Za-z]:\\\\Users\\\\[A-Za-z0-9_.-]+",
)
ALLOWED_SUFFIXES = {".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".sh"}
ALLOWED_NAMES = {".gitignore", "LICENSE", "Makefile"}
LOCAL_IGNORED_DIRS: frozenset[str] = frozenset({
    "__pycache__",
    ".pytest_cache",
    ".git",
    ".mypy_cache",
    ".venv",
    "venv",
    "data",
    "outputs",
    "runs",
    "results",
})
BUILD_ARTIFACT_DIRS: frozenset[str] = frozenset({"build", "dist"})


def _is_build_artifact_name(name: str) -> bool:
    return name in BUILD_ARTIFACT_DIRS or name.endswith(".egg-info")


def _iter_py_files(root: Path) -> list[Path]:
    files = []
    for p in sorted(root.rglob("*.py")):
        rel_parts = p.relative_to(root).parts
        if any(part in LOCAL_IGNORED_DIRS or _is_build_artifact_name(part) for part in rel_parts):
            continue
        files.append(p)
    return files


def _module_name_for_path(root: Path, path: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _extract_module_exports(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                for sub in ast.walk(tgt):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        names.add(sub.id)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                names.add(node.target.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
    return names


def check_ast_and_cross_module_imports(root: Path = CODE_DIR) -> list[str]:
    """Check 1: Parse every .py file and resolve all internal module/symbol imports."""
    errors: list[str] = []
    py_files = _iter_py_files(root)
    if not py_files:
        return ["No .py files found under package root."]

    mod_to_path: dict[str, Path] = {}
    mod_to_tree: dict[str, ast.Module] = {}
    mod_to_exports: dict[str, set[str]] = {}
    packages: set[str] = set()

    for path in py_files:
        rel = path.relative_to(root)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        except SyntaxError as exc:
            errors.append(f"SyntaxError in {rel}:{exc.lineno}: {exc.msg}")
            continue
        mod = _module_name_for_path(root, path)
        mod_to_path[mod] = path
        mod_to_tree[mod] = tree
        mod_to_exports[mod] = _extract_module_exports(tree)
        if path.name == "__init__.py":
            packages.add(mod)

    # Also treat directory packages without __init__.py (like scripts/) as namespace packages
    for mod in list(mod_to_path):
        parts = mod.split(".")
        for i in range(1, len(parts)):
            packages.add(".".join(parts[:i]))

    local_roots = {m.split(".")[0] for m in mod_to_path if m} | {"scorespacing", "scripts", "tests"}

    for mod, tree in sorted(mod_to_tree.items()):
        path = mod_to_path[mod]
        rel = path.relative_to(root)
        is_pkg = path.name == "__init__.py"
        pkg_parts = mod.split(".") if is_pkg else mod.split(".")[:-1]

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in local_roots and alias.name not in mod_to_path and alias.name not in packages:
                        errors.append(f"{rel}:{node.lineno}: missing local module in `import {alias.name}`")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    up = node.level - 1
                    if up > len(pkg_parts):
                        errors.append(f"{rel}:{node.lineno}: relative import escapes package root")
                        continue
                    base_parts = pkg_parts[: len(pkg_parts) - up] if up > 0 else list(pkg_parts)
                    if node.module:
                        base_parts = base_parts + node.module.split(".")
                    target_mod = ".".join(p for p in base_parts if p)
                else:
                    if not node.module:
                        continue
                    top = node.module.split(".")[0]
                    if top not in local_roots:
                        continue
                    target_mod = node.module

                if target_mod not in mod_to_path and target_mod not in packages:
                    errors.append(f"{rel}:{node.lineno}: missing local module `{target_mod}`")
                    continue

                exports = mod_to_exports.get(target_mod, set())
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    sub_mod = f"{target_mod}.{alias.name}" if target_mod else alias.name
                    if alias.name not in exports and sub_mod not in mod_to_path and sub_mod not in packages:
                        errors.append(
                            f"{rel}:{node.lineno}: symbol `{alias.name}` not found in `{target_mod}`"
                        )
    return errors


def _collect_store_names(node: ast.AST, out: set[str]) -> None:
    if isinstance(node, ast.Name):
        out.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List, ast.Starred)):
        elts = [node.value] if isinstance(node, ast.Starred) else node.elts
        for e in elts:
            _collect_store_names(e, out)


def _collect_local_bindings(stmts: list[ast.AST], *, include_walrus: bool = True) -> set[str]:
    """Collect names bound in the current lexical scope (stopping at nested function/class/comprehension scopes)."""
    bound: set[str] = set()

    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            if include_walrus:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                        bound.add(sub.target.id)
            return
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                _collect_store_names(tgt, bound)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                bound.add(node.target.id)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                bound.add(node.target.id)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _collect_store_names(node.target, bound)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _collect_store_names(item.optional_vars, bound)
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                bound.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
        elif isinstance(node, ast.NamedExpr) and include_walrus:
            if isinstance(node.target, ast.Name):
                bound.add(node.target.id)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    for s in stmts:
        _visit(s)
    return bound


def check_undefined_globals(root: Path = CODE_DIR) -> list[str]:
    """Check 2: Lexical AST scan for undefined names/globals across all .py files."""
    errors: list[str] = []
    builtin_names = set(dir(builtins)) | {
        "__file__",
        "__name__",
        "__doc__",
        "__package__",
        "__spec__",
        "__builtins__",
        "__all__",
        "__cached__",
        "__loader__",
    }

    for path in _iter_py_files(root):
        rel = path.relative_to(root)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        postponed_ann = any(
            isinstance(n, ast.ImportFrom)
            and n.module == "__future__"
            and any(a.name == "annotations" for a in n.names)
            for n in tree.body
        )
        mod_bindings = builtin_names | _collect_local_bindings(tree.body)

        def _check_expr(node: ast.AST | None, scopes: list[set[str]]) -> None:
            if node is None:
                return
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Load):
                    if not any(node.id in sc for sc in scopes):
                        errors.append(f"{rel}:{node.lineno}: undefined name `{node.id}`")
                return
            if isinstance(node, ast.Lambda):
                arg_names = {
                    a.arg
                    for a in (
                        list(node.args.posonlyargs)
                        + list(node.args.args)
                        + list(node.args.kwonlyargs)
                        + ([node.args.vararg] if node.args.vararg else [])
                        + ([node.args.kwarg] if node.args.kwarg else [])
                    )
                }
                for d in list(node.args.defaults) + [x for x in node.args.kw_defaults if x is not None]:
                    _check_expr(d, scopes)
                _check_expr(node.body, scopes + [arg_names])
                return
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                comp_scope: set[str] = set()
                for idx, gen in enumerate(node.generators):
                    _check_expr(gen.iter, scopes if idx == 0 else scopes + [comp_scope])
                    _collect_store_names(gen.target, comp_scope)
                    for cond in gen.ifs:
                        _check_expr(cond, scopes + [comp_scope])
                if isinstance(node, ast.DictComp):
                    _check_expr(node.key, scopes + [comp_scope])
                    _check_expr(node.value, scopes + [comp_scope])
                else:
                    _check_expr(node.elt, scopes + [comp_scope])
                return
            for child in ast.iter_child_nodes(node):
                _check_expr(child, scopes)

        def _check_stmts(stmts: list[ast.AST], scopes: list[set[str]]) -> None:
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for dec in stmt.decorator_list:
                        _check_expr(dec, scopes)
                    for d in list(stmt.args.defaults) + [x for x in stmt.args.kw_defaults if x is not None]:
                        _check_expr(d, scopes)
                    if not postponed_ann:
                        for a in (
                            list(stmt.args.posonlyargs)
                            + list(stmt.args.args)
                            + list(stmt.args.kwonlyargs)
                            + ([stmt.args.vararg] if stmt.args.vararg else [])
                            + ([stmt.args.kwarg] if stmt.args.kwarg else [])
                        ):
                            _check_expr(a.annotation, scopes)
                        _check_expr(stmt.returns, scopes)
                    param_names = {
                        a.arg
                        for a in (
                            list(stmt.args.posonlyargs)
                            + list(stmt.args.args)
                            + list(stmt.args.kwonlyargs)
                            + ([stmt.args.vararg] if stmt.args.vararg else [])
                            + ([stmt.args.kwarg] if stmt.args.kwarg else [])
                        )
                    }
                    fn_scope = param_names | _collect_local_bindings(stmt.body)
                    _check_stmts(stmt.body, scopes + [fn_scope])
                elif isinstance(stmt, ast.ClassDef):
                    for dec in stmt.decorator_list:
                        _check_expr(dec, scopes)
                    for b in stmt.bases:
                        _check_expr(b, scopes)
                    for kw in stmt.keywords:
                        _check_expr(kw.value, scopes)
                    # Class body bindings are visible to class body statements, NOT as enclosing scope for methods.
                    cls_local = _collect_local_bindings(stmt.body)
                    for sub in stmt.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            _check_stmts([sub], scopes)
                        else:
                            _check_stmts([sub], scopes + [cls_local])
                elif isinstance(stmt, ast.AnnAssign):
                    if not postponed_ann:
                        _check_expr(stmt.annotation, scopes)
                    if not isinstance(stmt.target, ast.Name):
                        _check_expr(stmt.target, scopes)
                    _check_expr(stmt.value, scopes)
                elif isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Pass, ast.Break, ast.Continue)):
                    continue
                elif isinstance(stmt, (ast.If, ast.While)):
                    _check_expr(stmt.test, scopes)
                    _check_stmts(stmt.body, scopes)
                    _check_stmts(stmt.orelse, scopes)
                elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                    _check_expr(stmt.iter, scopes)
                    if not isinstance(stmt.target, ast.Name):
                        _check_expr(stmt.target, scopes)
                    _check_stmts(stmt.body, scopes)
                    _check_stmts(stmt.orelse, scopes)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        _check_expr(item.context_expr, scopes)
                    _check_stmts(stmt.body, scopes)
                elif isinstance(stmt, ast.Try):
                    _check_stmts(stmt.body, scopes)
                    for h in stmt.handlers:
                        _check_expr(h.type, scopes)
                        _check_stmts(h.body, scopes)
                    _check_stmts(stmt.orelse, scopes)
                    _check_stmts(stmt.finalbody, scopes)
                else:
                    for child in ast.iter_child_nodes(stmt):
                        _check_expr(child, scopes)

        _check_stmts(tree.body, [mod_bindings])
    return errors


def _parse_req_file(path: Path, seen: set[Path] | None = None) -> set[str]:
    if seen is None:
        seen = set()
    resolved = path.resolve()
    if resolved in seen:
        return set()
    seen.add(resolved)
    pkgs: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-r "):
            inc = (path.parent / line[3:].strip()).resolve()
            if inc.is_file():
                pkgs |= _parse_req_file(inc, seen)
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+)", line)
        if m:
            pkgs.add(m.group(1).lower().replace("_", "-"))
    return pkgs


def _parse_pyproject_stdlib_fallback(text: str) -> dict:
    """Minimal pure-stdlib parser for ScoreSpacing's pyproject.toml sections on Python 3.10 (no tomllib)."""
    data: dict[str, dict] = {"project": {"dependencies": [], "optional-dependencies": {}, "scripts": {}}}
    section = ""
    current_list_key: tuple[str, str] | None = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            current_list_key = None
            continue
        if current_list_key is not None:
            for item in re.findall(r'"([^"]+)"|\'([^\']+)\'', line):
                val = item[0] or item[1]
                sec_name, key_name = current_list_key
                if sec_name == "project":
                    data["project"]["dependencies"].append(val)
                else:
                    data["project"]["optional-dependencies"].setdefault(key_name, []).append(val)
            if "]" in line:
                current_list_key = None
            continue
        if section == "project" and line.startswith("dependencies") and "=" in line:
            rhs = line.split("=", 1)[1].strip()
            for item in re.findall(r'"([^"]+)"|\'([^\']+)\'', rhs):
                data["project"]["dependencies"].append(item[0] or item[1])
            if "[" in rhs and "]" not in rhs:
                current_list_key = ("project", "dependencies")
        elif section == "project.optional-dependencies" and "=" in line:
            key, rhs = (x.strip() for x in line.split("=", 1))
            target = data["project"]["optional-dependencies"].setdefault(key, [])
            for item in re.findall(r'"([^"]+)"|\'([^\']+)\'', rhs):
                target.append(item[0] or item[1])
            if "[" in rhs and "]" not in rhs:
                current_list_key = ("optional", key)
        elif section == "project.scripts" and "=" in line:
            key, rhs = (x.strip() for x in line.split("=", 1))
            m = re.match(r'^["\'](.+)["\']$', rhs)
            if m:
                data["project"]["scripts"][key] = m.group(1)
    return data


def _load_pyproject(root: Path) -> dict:
    pyproj = root / "pyproject.toml"
    if not pyproj.is_file():
        raise FileNotFoundError(f"Missing pyproject.toml at {pyproj}")
    raw_text = pyproj.read_text(encoding="utf-8")
    fallback = _parse_pyproject_stdlib_fallback(raw_text)
    if sys.version_info >= (3, 11):
        import tomllib

        parsed = tomllib.loads(raw_text)
        # Self-check that Python 3.10 pure-stdlib fallback stays exact on every checked section.
        proj = parsed.get("project", {})
        if (
            fallback["project"]["dependencies"] != proj.get("dependencies", [])
            or fallback["project"]["optional-dependencies"] != proj.get("optional-dependencies", {})
            or fallback["project"]["scripts"] != proj.get("scripts", {})
        ):
            raise AssertionError("Python 3.10 pyproject.toml fallback parser drifted from tomllib.")
        return parsed
    return fallback


def _dist_names_from_specifiers(specs: list[str]) -> set[str]:
    out: set[str] = set()
    for s in specs:
        m = re.match(r"^([A-Za-z0-9_.-]+)", s.strip())
        if m:
            out.add(m.group(1).lower().replace("_", "-"))
    return out


def check_paths_configs_and_entrypoints(root: Path = CODE_DIR) -> list[str]:
    """Check 3: Validate script ROOT patterns, config JSON assets, and pyproject console entrypoints."""
    errors: list[str] = []
    for p in sorted((root / "scripts").glob("*.py")):
        src = p.read_text(encoding="utf-8")
        if "Path(__file__).resolve().parents[1]" not in src:
            errors.append(f"{p.relative_to(root)} does not resolve package ROOT via Path(__file__).resolve().parents[1]")

    for cfg_path in sorted((root / "configs").glob("*.json")):
        try:
            json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {cfg_path.relative_to(root)}: {exc}")

    # Verify pyproject.toml [project.scripts] entrypoints resolve to real functions
    data = _load_pyproject(root)
    scripts_cfg = data.get("project", {}).get("scripts", {})
    for cli_name, target in scripts_cfg.items():
        if ":" not in target:
            errors.append(f"Invalid console script target `{cli_name} = {target}` in pyproject.toml")
            continue
        mod_name, attr_name = target.split(":", 1)
        mod_file = root / Path(*mod_name.split(".")).with_suffix(".py")
        if not mod_file.is_file():
            errors.append(f"Console script `{cli_name}` points to missing module {mod_file.relative_to(root)}")
            continue
        tree = ast.parse(mod_file.read_text(encoding="utf-8"), filename=str(mod_file))
        exports = _extract_module_exports(tree)
        if attr_name not in exports:
            errors.append(f"Console script `{cli_name}` points to missing symbol `{attr_name}` in `{mod_name}`")
    return errors


def check_dependencies_reconciliation(root: Path = CODE_DIR) -> list[str]:
    """Check 4: AST third-party imports 100% reconciled against pyproject.toml and requirements-*.txt."""
    errors: list[str] = []
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    local_roots = {"scorespacing", "scripts", "tests"}

    data = _load_pyproject(root)
    proj_deps = _dist_names_from_specifiers(data.get("project", {}).get("dependencies", []))
    opt_groups = data.get("project", {}).get("optional-dependencies", {})
    opt_deps: set[str] = set()
    for grp_specs in opt_groups.values():
        opt_deps |= _dist_names_from_specifiers(grp_specs)

    req_files = [
        root / "requirements.txt",
        root / "requirements-qwen25.txt",
        root / "requirements-modern.txt",
        root / "requirements-qwen4.txt",
    ]
    req_sets: dict[str, set[str]] = {}
    for rf in req_files:
        if not rf.is_file():
            errors.append(f"Missing requirements file: {rf.name}")
        else:
            req_sets[rf.name] = _parse_req_file(rf)

    # Walk every .py file tracking whether each import is at module top level or guarded inside function/try.
    found_imports: dict[str, list[tuple[str, int, bool]]] = {}

    for path in _iter_py_files(root):
        rel = str(path.relative_to(root))
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)

        def _walk(node: ast.AST, guarded: bool) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Try)):
                for child in ast.iter_child_nodes(node):
                    _walk(child, True)
                return
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if (top not in stdlib or top in VERSION_GATED_STDLIB) and top not in local_roots:
                        found_imports.setdefault(top, []).append((rel, node.lineno, guarded))
                return
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if (top not in stdlib or top in VERSION_GATED_STDLIB) and top not in local_roots:
                    found_imports.setdefault(top, []).append((rel, node.lineno, guarded))
                return
            for child in ast.iter_child_nodes(node):
                _walk(child, guarded)

        _walk(tree, False)

    for imp_name, locs in sorted(found_imports.items()):
        dist = IMPORT_TO_DIST.get(imp_name, imp_name.lower().replace("_", "-"))
        if imp_name in VERSION_GATED_STDLIB:
            unguarded = [f"{r}:{ln}" for r, ln, g in locs if not g]
            if unguarded:
                errors.append(f"Python 3.11+ stdlib import `{imp_name}` is unguarded at top-level: {unguarded}")
            continue

        if imp_name in OPTIONAL_IMPORTS:
            unguarded = [f"{r}:{ln}" for r, ln, g in locs if not g]
            if unguarded:
                errors.append(f"Optional import `{imp_name}` is unguarded at top-level: {unguarded}")
            continue

        if dist not in proj_deps:
            errors.append(f"Third-party import `{imp_name}` (dist `{dist}`) missing from pyproject.toml dependencies")
        for rname, rset in req_sets.items():
            if dist not in rset:
                errors.append(f"Third-party import `{imp_name}` (dist `{dist}`) missing from {rname}")
    return errors


def _extract_argparse_spec(script_path: Path, root: Path) -> tuple[set[str], dict[str, set[str]]]:
    """Extract all defined --flags and static choice sets from a script via AST."""
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    consts: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            try:
                consts[node.target.id] = ast.literal_eval(node.value)
            except Exception:
                pass

    flags: set[str] = set()
    choices_map: dict[str, set[str]] = {}

    def _resolve_choices(expr: ast.AST) -> set[str] | None:
        try:
            val = ast.literal_eval(expr)
            if isinstance(val, (tuple, list, set, frozenset)):
                return {str(v) for v in val}
        except Exception:
            pass
        # Handle tuple(DEFAULT_MODELS.keys()) or DEFAULT_MODELS.keys()
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id in {"tuple", "list", "set"} and len(expr.args) == 1:
            return _resolve_choices(expr.args[0])
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Attribute)
            and expr.func.attr == "keys"
            and isinstance(expr.func.value, ast.Name)
            and expr.func.value.id in consts
            and isinstance(consts[expr.func.value.id], dict)
        ):
            return {str(k) for k in consts[expr.func.value.id].keys()}  # type: ignore[union-attr]
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            opt_flags = []
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-"):
                    flags.add(arg.value)
                    opt_flags.append(arg.value)
            for kw in node.keywords:
                if kw.arg == "choices":
                    cset = _resolve_choices(kw.value)
                    if cset is not None:
                        for f in opt_flags:
                            choices_map[f] = cset
    if not flags:
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.startswith("scorespacing."):
                if any(a.name == "main" for a in node.names):
                    delegated = root / Path(*node.module.split(".")).with_suffix(".py")
                    if delegated.is_file() and delegated != script_path:
                        return _extract_argparse_spec(delegated, root)
    return flags, choices_map


def _extract_valid_method_sets(root: Path) -> tuple[set[str], set[str]]:
    """Extract METHODS | METHOD_ALIASES from common.py and QWEN4_SUPPORTED_METHODS from qwen4_moe.py via AST."""
    common_tree = ast.parse((root / "scorespacing" / "backbones" / "common.py").read_text(encoding="utf-8"))
    qwen4_tree = ast.parse((root / "scorespacing" / "backbones" / "qwen4_moe.py").read_text(encoding="utf-8"))

    def _eval_const(expr: ast.AST, env: dict[str, object]) -> object:
        if isinstance(expr, ast.Name) and expr.id in env:
            return env[expr.id]
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            left = _eval_const(expr.left, env)
            right = _eval_const(expr.right, env)
            if isinstance(left, tuple) and isinstance(right, tuple):
                return left + right
            if isinstance(left, list) and isinstance(right, list):
                return left + right
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            items: list[object] = []
            for elt in expr.elts:
                if isinstance(elt, ast.Starred):
                    items.extend(_eval_const(elt.value, env))  # type: ignore[arg-type]
                else:
                    items.append(_eval_const(elt, env))
            if isinstance(expr, ast.Tuple):
                return tuple(items)
            if isinstance(expr, ast.List):
                return items
            return set(items)
        return ast.literal_eval(expr)

    def _const_from_tree(tree: ast.Module, name: str):
        env: dict[str, object] = {}
        for node in tree.body:
            target_id = None
            val_node = None
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                target_id, val_node = node.target.id, node.value
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                target_id, val_node = node.targets[0].id, node.value
            if target_id is not None and val_node is not None:
                try:
                    env[target_id] = _eval_const(val_node, env)
                except Exception:
                    pass
                if target_id == name and name in env:
                    return env[name]
        raise RuntimeError(f"Could not resolve constant {name}")

    methods = set(_const_from_tree(common_tree, "METHODS"))
    aliases = set(_const_from_tree(common_tree, "METHOD_ALIASES").keys())
    qwen4_methods = set(_const_from_tree(qwen4_tree, "QWEN4_SUPPORTED_METHODS"))
    return methods | aliases, qwen4_methods


def check_readme_commands_vs_argparse(root: Path = CODE_DIR) -> list[str]:
    """Check 5: Reconcile every bash command in README.md against real script paths, flags, choices, and configs."""
    errors: list[str] = []
    readme = root / "README.md"
    if not readme.is_file():
        return ["Missing README.md"]
    text = readme.read_text(encoding="utf-8")

    valid_methods, valid_qwen4_methods = _extract_valid_method_sets(root)
    parser_cache: dict[Path, tuple[set[str], dict[str, set[str]]]] = {}

    blocks = re.findall(r"```bash\s*\n(.*?)```", text, flags=re.DOTALL)
    checked_cmds = 0
    for block in blocks:
        # Join backslash-continued lines
        joined_lines: list[str] = []
        buf = ""
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                if buf:
                    joined_lines.append(buf)
                    buf = ""
                continue
            if line.endswith("\\"):
                buf += " " + line[:-1].strip()
            else:
                buf = (buf + " " + line).strip() if buf else line
                joined_lines.append(buf)
                buf = ""
        if buf:
            joined_lines.append(buf)

        for cmd_str in joined_lines:
            try:
                tokens = shlex.split(cmd_str)
            except ValueError as exc:
                errors.append(f"Unparseable bash command in README.md: {cmd_str!r} ({exc})")
                continue
            # Strip leading VAR=val assignments
            idx = 0
            while idx < len(tokens) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[idx]):
                idx += 1
            if idx >= len(tokens):
                continue
            exe = tokens[idx]
            if exe not in {"python", "python3"}:
                continue
            if idx + 1 >= len(tokens):
                continue
            script_rel = tokens[idx + 1]
            if not script_rel.endswith(".py"):
                continue
            script_path = root / script_rel
            if not script_path.is_file():
                errors.append(f"README.md references missing script `{script_rel}`")
                continue
            checked_cmds += 1
            if script_path not in parser_cache:
                parser_cache[script_path] = _extract_argparse_spec(script_path, root)
            valid_flags, choices_map = parser_cache[script_path]

            args = tokens[idx + 2 :]
            i = 0
            while i < len(args):
                tok = args[i]
                if tok.startswith("-"):
                    flag = tok.split("=", 1)[0]
                    if flag not in valid_flags:
                        errors.append(f"README.md passes unknown flag `{flag}` to `{script_rel}`")
                    vals: list[str] = []
                    if "=" in tok:
                        vals = [tok.split("=", 1)[1]]
                        i += 1
                    else:
                        i += 1
                        while i < len(args) and not args[i].startswith("-"):
                            vals.append(args[i])
                            i += 1
                    if flag in choices_map:
                        for v in vals:
                            if v not in choices_map[flag]:
                                errors.append(
                                    f"README.md passes invalid value `{v}` for `{flag}` on `{script_rel}` "
                                    f"(allowed: {sorted(choices_map[flag])})"
                                )
                    if flag == "--methods":
                        allowed_m = valid_qwen4_methods if script_path.name == "eval_qwen4_moe.py" else valid_methods
                        for v in vals:
                            if v not in allowed_m:
                                errors.append(
                                    f"README.md passes unknown method `{v}` to `{script_rel}`"
                                )
                else:
                    i += 1

    if checked_cmds < 5:
        errors.append(f"Expected >= 5 Python CLI commands in README.md, only found {checked_cmds}")
    return errors


def check_leakage_and_tree_hygiene(root: Path = CODE_DIR, *, strict_clean_tree: bool = False) -> list[str]:
    """Check 6a: Zero hardcoded paths, no symlinks/binaries; strict mode also rejects build/ & *.egg-info/."""
    errors: list[str] = []
    for child in sorted(root.rglob("*")):
        rel = child.relative_to(root)
        if any(part in LOCAL_IGNORED_DIRS for part in rel.parts):
            continue
        if any(_is_build_artifact_name(part) for part in rel.parts):
            if strict_clean_tree and len(rel.parts) == 1:
                errors.append(f"Leftover build/packaging artifact inside release source tree: {rel}")
            continue
        if child.is_symlink():
            errors.append(f"Forbidden symlink inside open-source package: {rel}")
            continue
        if not child.is_file():
            continue
        if FORBIDDEN_LEAK_RE.search(str(rel)):
            errors.append(f"Sensitive/internal pattern in path: {rel}")
        if child.suffix.lower() not in ALLOWED_SUFFIXES and child.name not in ALLOWED_NAMES:
            errors.append(f"Unexpected non-text file in open-source package: {rel}")
            continue
        try:
            text = child.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"Non-UTF-8 file in open-source package: {rel}")
            continue
        m = FORBIDDEN_LEAK_RE.search(text)
        if m:
            errors.append(f"Hardcoded machine path {m.group(0)!r} in {rel}")
    return errors


def check_isolated_pip_install(
    root: Path = CODE_DIR,
    *,
    require: bool = False,
    strict_clean_tree: bool = False,
) -> list[str]:
    """Check 6b: Clean isolated-copy `pip install --no-deps --no-build-isolation` with zero new source-tree pollution."""
    has_build_tools = (
        subprocess.run(
            [sys.executable, "-c", "import pip, setuptools"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )
    if not has_build_tools:
        if require:
            return ["pip and/or setuptools unavailable for required isolated install check."]
        print("[SKIP] Isolated pip install check (setuptools/pip not installed in this Python)", flush=True)
        return []

    errors: list[str] = []
    pre_existing = {p.name for p in root.iterdir() if _is_build_artifact_name(p.name)}
    with tempfile.TemporaryDirectory(prefix="scorespacing_iso_install_") as td:
        src_copy = Path(td) / "src"
        site_dir = Path(td) / "site"
        shutil.copytree(
            root,
            src_copy,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
                ".pytest_cache",
                ".git",
                ".venv",
                "venv",
                "data",
                "outputs",
                "runs",
                "results",
                "build",
                "dist",
                "*.egg-info",
            ),
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-build-isolation",
                "--target",
                str(site_dir),
                str(src_copy),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            errors.append(
                f"Isolated pip install failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
            return errors
        if not (site_dir / "scorespacing" / "__init__.py").is_file():
            errors.append("Isolated pip install did not install scorespacing/__init__.py into target site-packages")
        if not list(site_dir.glob("scorespacing-*.dist-info")):
            errors.append("Isolated pip install did not produce scorespacing-*.dist-info metadata")
        for module in (root / "scorespacing").rglob("*.py"):
            rel = module.relative_to(root)
            if not (site_dir / rel).is_file():
                errors.append(f"Missing installed module: {rel}")

    # Confirm isolated install did NOT introduce any new build/ or *.egg-info/ into source tree.
    post_existing = {p.name for p in root.iterdir() if _is_build_artifact_name(p.name)}
    new_artifacts = sorted(post_existing - pre_existing)
    if new_artifacts:
        errors.append(f"Isolated install polluted source tree with new artifacts: {new_artifacts}")
    if strict_clean_tree and post_existing:
        errors.append(f"Source tree contains build/packaging artifacts in strict mode: {sorted(post_existing)}")
    return errors


def run_all_checks(*, require_install_check: bool = False, strict_clean_tree: bool = False) -> int:
    checks = [
        ("1. AST syntax & cross-module import/symbol resolution", check_ast_and_cross_module_imports),
        ("2. AST undefined-global lexical scope scan", check_undefined_globals),
        ("3. Script paths, config JSONs & pyproject console entrypoints", check_paths_configs_and_entrypoints),
        ("4. Third-party dependency reconciliation (pyproject + requirements)", check_dependencies_reconciliation),
        ("5. README.md command <-> script argparse exact reconciliation", check_readme_commands_vs_argparse),
        (
            "6a. Zero-leakage & clean source-tree hygiene scan",
            lambda: check_leakage_and_tree_hygiene(CODE_DIR, strict_clean_tree=strict_clean_tree),
        ),
        (
            "6b. Isolated clean-copy pip install (--no-deps --no-build-isolation)",
            lambda: check_isolated_pip_install(
                CODE_DIR, require=require_install_check, strict_clean_tree=strict_clean_tree
            ),
        ),
    ]
    all_ok = True
    for title, fn in checks:
        errs = fn()
        if errs:
            all_ok = False
            print(f"[FAIL] {title}")
            for e in errs:
                print(f"  - {e}")
        else:
            print(f"[PASS] {title}")
    print("ALL_RELEASE_HYGIENE_CHECKS_PASSED" if all_ok else "RELEASE_HYGIENE_CHECKS_FAILED")
    return 0 if all_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Run ScoreSpacing static & release hygiene verification checks.")
    ap.add_argument(
        "--require-install-check",
        action="store_true",
        help="Fail instead of skipping if pip/setuptools are unavailable for isolated install verification.",
    )
    ap.add_argument(
        "--strict-clean-tree",
        action="store_true",
        help="Reject pre-existing build/, dist/, or *.egg-info/ artifacts in the repository root (for release gates).",
    )
    args = ap.parse_args()
    return run_all_checks(
        require_install_check=args.require_install_check,
        strict_clean_tree=args.strict_clean_tree,
    )


if __name__ == "__main__":
    raise SystemExit(main())

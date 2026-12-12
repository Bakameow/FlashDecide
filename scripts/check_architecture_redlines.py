#!/usr/bin/env python3
"""Automated Architectural & Portability Redline Gatekeeper for FlashDecide PRs.

Enforces:
1. Zero domain-specific business hardcoding inside core `packages/`.
2. Strict unidirectional dependency layering across protocol / evo / accel.
3. Ban on unseeded module-level global RNG calls (`random.choice`, `random.sample`, etc.) in `packages/`.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGES_DIR = REPO_ROOT / "packages"

BANNED_DOMAIN_LITERALS = (
    "隐性广告",
    "软广",
    "带货",
    "毒性言论",
    "攻击性言论",
    "仇恨言论",
    "hatespeech",
    "non_toxic",
    "organic",
)

BANNED_GLOBAL_RANDOM_CALLS = {
    "random",
    "randint",
    "randrange",
    "choice",
    "choices",
    "sample",
    "shuffle",
    "uniform",
}


def check_file(py_path: Path) -> list[str]:
    errors: list[str] = []
    rel = py_path.relative_to(REPO_ROOT).as_posix()
    source = py_path.read_text(encoding="utf-8")

    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as exc:
        return [f"{rel}:{exc.lineno}: SyntaxError: {exc.msg}"]

    # 1. Check string literals (excluding module/class/function docstrings) for domain hardcoding
    docstring_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                docstring_nodes.add(id(node.body[0].value))

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_nodes:
            lower_val = node.value.lower()
            for banned in BANNED_DOMAIN_LITERALS:
                if banned.lower() in lower_val:
                    errors.append(
                        f"{rel}:{node.lineno}: Domain hardcoding detected ({banned!r}). "
                        "Move domain specifics to domain_packs/ or tests/."
                    )

    # 2. Layer import boundary checks
    is_protocol = rel.startswith("packages/flashdecide-protocol/")
    is_evo = rel.startswith("packages/flashdecide-evo/")

    imported_random_module_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top == "random":
                    imported_random_module_aliases.add(alias.asname or "random")
                if is_protocol and top in {"flashdecide_evo", "flashdecide_accel", "vllm", "torch", "triton"}:
                    errors.append(f"{rel}:{node.lineno}: flashdecide-protocol must not import {top!r}.")
                if is_evo and top in {"flashdecide_accel", "vllm", "triton"}:
                    errors.append(f"{rel}:{node.lineno}: flashdecide-evo must not import {top!r} internals.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if is_protocol and top in {"flashdecide_evo", "flashdecide_accel", "vllm", "torch", "triton"}:
                errors.append(f"{rel}:{node.lineno}: flashdecide-protocol must not import from {top!r}.")
            if is_evo and top in {"flashdecide_accel", "vllm", "triton"}:
                errors.append(f"{rel}:{node.lineno}: flashdecide-evo must not import from {top!r} internals.")
            if top == "random":
                for alias in node.names:
                    if alias.name in BANNED_GLOBAL_RANDOM_CALLS:
                        errors.append(
                            f"{rel}:{node.lineno}: Unseeded global random.{alias.name} import banned; "
                            "instantiate random.Random(derived_seed) explicitly."
                        )

    # 3. Ban module-level `random.<fn>(...)` calls (require explicit `random.Random(seed)`)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in imported_random_module_aliases
            and node.func.attr in BANNED_GLOBAL_RANDOM_CALLS
        ):
            errors.append(
                f"{rel}:{node.lineno}: Unseeded global {node.func.value.id}.{node.func.attr}() call banned; "
                "use an explicit random.Random(derived_seed) instance."
            )

    return errors


def main() -> int:
    all_errors: list[str] = []
    py_files = sorted(PACKAGES_DIR.rglob("*.py"))
    for py_file in py_files:
        all_errors.extend(check_file(py_file))

    if all_errors:
        print("FAILED Architectural Redline Checks:", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"PASSED Architectural Redline Checks across {len(py_files)} core package files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

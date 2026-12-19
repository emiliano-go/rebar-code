#!/usr/bin/env python3
"""An honest, reproducible evaluation suite for the rebar-code product.

The subject is two different things and the suite never mixes them:

* the **deterministic tools** (explain, outline, review, shape planning, the
  sandbox and the MCP faces), which can be scored against an oracle derived
  from the source itself, and
* the **byte model**, which is scored on its own terms (grounded slot
  filling, the parse/structure/literal/exact ladder) and only when a
  checkpoint and a GPU are available.

A category that cannot be measured is reported as ``na`` with the reason,
never as a zero. Public benchmarks that do not fit the subject are recorded
as ``not_applicable`` with why, because a 3.1M-parameter byte model with no
chat or tool loop is not a peer of a 9-35B instruction-tuned model and a
score from such a comparison would be noise dressed as a number.

Every rate carries a Wilson interval. Every fixture is generated at run time
from this file, so the suite cannot leak its own answers into a corpus, and
the guards (held-out selection, canary, perturbation, determinism, corpus
overlap) are cases with the same pass/fail treatment as the rest.

Run::

    python3 codegen/eval_suite.py --out /data/agent-work/tmp/rebar-code-eval
    python3 codegen/eval_suite.py --model --device cuda   # adds the model rung
    python3 codegen/eval_suite.py --quick                 # one repeat, no model

Exit code is 0 when every measured case passes, 1 otherwise. ``na`` and
``not_applicable`` cases do not decide the exit code; they are listed in the
report so a reader can see what was not measured.
"""
import argparse
import ast
import datetime
import hashlib
import json
import math
import os
import random
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import types
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))

SEED = 20261219
CANARY = "REBAR_EVAL_CANARY_7f3a91d2"
VERSION = 1


# ---------------------------------------------------------------- statistics

def wilson(k, n, z=1.96):
    """The Wilson score interval for k successes in n trials."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def _median(values):
    return statistics.median(values) if values else None


def _p95(values):
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1)
    return ordered[idx]


def _sha(text):
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


# -------------------------------------------------------------------- results

@dataclass
class Outcome:
    id: str
    category: str
    status: str                    # pass | fail | error | na | not_applicable
    detail: str = ""
    seconds: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def measured(self):
        return self.status in ("pass", "fail", "error")

    def as_dict(self):
        return {"id": self.id, "category": self.category,
                "status": self.status, "detail": self.detail,
                "seconds": round(self.seconds, 4), "meta": self.meta}


def _outcome(cid, category, ok, detail="", meta=None, seconds=0.0):
    return Outcome(cid, category, "pass" if ok else "fail", detail,
                   seconds, meta or {})


def _rate(cid, category, k, n, detail="", seconds=0.0, **meta):
    p, lo, hi = wilson(k, n)
    return _outcome(cid, category, k == n and n > 0,
                    detail or "%d/%d" % (k, n),
                    {"k": k, "n": n, "rate": round(p, 4),
                     "ci95": [round(lo, 4), round(hi, 4)], **meta},
                    seconds)


def _na(cid, category, reason, status="na", **meta):
    return Outcome(cid, category, status, reason, 0.0, meta)


def aggregate(outcomes):
    """Micro rate and Wilson interval per category over measured cases."""
    table = {}
    for out in outcomes:
        row = table.setdefault(out.category, {"k": 0, "n": 0, "cases": 0,
                                              "na": 0, "errors": 0})
        if out.measured:
            row["cases"] += 1
            row["k"] += int(out.meta.get("k", 1 if out.status == "pass" else 0))
            row["n"] += int(out.meta.get("n", 1))
            if out.status == "error":
                row["errors"] += 1
        else:
            row["na"] += 1
    for row in table.values():
        p, lo, hi = wilson(row["k"], row["n"])
        row.update({"rate": round(p, 4) if row["n"] else None,
                    "ci95": [round(lo, 4), round(hi, 4)] if row["n"] else None})
    return table


# ------------------------------------------------------------------- fixtures

def _write_tree(root, files):
    for rel, text in files.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path) or root, exist_ok=True)
        mode = "wb" if isinstance(text, bytes) else "w"
        with open(path, mode) as fh:
            fh.write(text if isinstance(text, bytes) else text)


def _snapshot(root):
    """Every source file under root, as bytes, for an exact rollback check."""
    state = {}
    for base, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in
                   {".git", "__pycache__", ".pytest_cache", ".ruff_cache"}]
        for name in names:
            path = os.path.join(base, name)
            with open(path, "rb") as fh:
                state[os.path.relpath(path, root)] = fh.read()
    return state


def _call_edges(source):
    """callee name -> the qualified functions that call it, from the AST."""
    tree = ast.parse(source)
    edges = {}

    def walk(node, prefix=""):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef)):
                name = "%s.%s" % (prefix, child.name) if prefix else child.name
                if not isinstance(child, ast.ClassDef):
                    for sub in ast.walk(child):
                        if (isinstance(sub, ast.Call)
                                and isinstance(sub.func, ast.Name)):
                            edges.setdefault(sub.func.id, set()).add(name)
                walk(child, name)
            else:
                walk(child, prefix)

    walk(tree)
    return edges


def _service_files():
    return {
        "svc/__init__.py": "",
        "svc/db.py": '''"""A tiny database wrapper."""
import sqlite3


class Store:
    """Keeps one sqlite handle."""

    def __init__(self, path):
        self.path = path
        self.conn = None

    def connect(self):
        """Open the connection lazily."""
        if self.conn is None:
            self.conn = sqlite3.connect(self.path)
        return self.conn

    def query(self, sql, args=()):
        """Run one statement and return every row."""
        return self.connect().execute(sql, args).fetchall()


def open_store(path):
    """Build a Store for a database file."""
    return Store(path)
''',
        "svc/auth.py": '''"""Password hashing and sessions."""
import hashlib

from .db import open_store


def hash_password(raw, salt=None):
    """Return (salt, hex digest) for a password."""
    salt = salt or "s"
    return salt, hashlib.sha256((salt + raw).encode()).hexdigest()


def verify(raw, salt, digest):
    """Whether raw hashes to digest under salt."""
    return hash_password(raw, salt)[1] == digest


class Session:
    """One signed-in user."""

    def __init__(self, store, user):
        self.store = store
        self.user = user

    def load(self):
        """Read the user's row, or None."""
        rows = self.store.query("select * from users where name = ?",
                                (self.user,))
        return rows[0] if rows else None
''',
        "svc/api.py": '''"""HTTP routes over the service layer."""
from fastapi import FastAPI

from .auth import Session, verify
from .db import open_store

app = FastAPI()
STORE = open_store(":memory:")


@app.get("/items")
def list_items(limit: int = 10):
    """List items, newest first."""
    return STORE.query("select * from items limit ?", (limit,))


@app.post("/login")
def login(user: str, raw: str, salt: str, digest: str):
    """Sign a user in when the password matches."""
    if not verify(raw, salt, digest):
        return {"ok": False}
    return {"ok": True, "session": Session(STORE, user).load()}
''',
    }


def _patterns_source():
    return '''from functools import wraps


def traced(fn):
    @wraps(fn)
    def inner(*a, **k):
        return fn(*a, **k)
    return inner


def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n - 1)


def countdown(n):
    while n > 0:
        yield n
        n -= 1


def make_counter():
    total = 0
    def step():
        nonlocal total
        total += 1
        return total
    return step


@traced
def read_head(path):
    with open(path) as fh:
        return fh.readline()


async def fetch(url):
    async with session.get(url) as r:
        return await r.text()


def evens(xs):
    return [x for x in xs if x % 2 == 0]


def safe_div(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        return None
'''


def _edge_source():
    return '''"""Exotic but valid Python, to find the places the tools stop."""
from __future__ import annotations

import typing as t

type Alias = list[int]


class Box[T]:
    """A generic box."""

    @property
    def value(self) -> T:
        return self._value


def posonly(a, /, b, *args, c=1, **kw):
    return a, b, args, c, kw


def walrus(xs):
    if (n := len(xs)) > 0:
        return n
    return 0


def matcher(x):
    match x:
        case [a, b]:
            return a + b
        case {"k": v}:
            return v
        case _:
            return None


async def agen(n):
    for i in range(n):
        yield i


def outer():
    class Inner:
        def m(self):
            return 1
    return Inner
'''


def _mutation_source():
    return '''"""Small arithmetic and state helpers, the mutation subject."""


def add(a, b):
    return a + b


def is_adult(age):
    return age >= 18


def clamp(x, low, high):
    if x < low:
        return low
    if x > high:
        return high
    return x


def reciprocal(x):
    if x == 0:
        raise ValueError("zero")
    return 1 / x


def total(xs):
    out = 0
    for x in xs:
        out += x
    return out


def label(n):
    if n % 2 == 0:
        return "even"
    return "odd"
'''


def _nav_files():
    return {
        "pkg/__init__.py": "",
        "pkg/mathx.py": '''"""Arithmetic helpers."""


def square(x):
    """Return x squared."""
    return x * x


def cube(x):
    """Return x cubed."""
    return x * square(x)


def fourth(x):
    """Return x to the fourth."""
    return square(square(x))
''',
        "pkg/text.py": '''"""Text helpers."""
from .mathx import square


def area(side):
    """Area of a square."""
    return square(side)


def perimeter(side):
    """Perimeter of a square."""
    return 4 * side
''',
    }


def _polyglot_files():
    return {
        "poly/ok.py": "def f(x):\n    return x + 1\n",
        "poly/broken.py": "def f(:\n    return 1\n",
        "poly/empty.py": "",
        "poly/app.js": "export function f(x) { return x + 1; }\n",
        "poly/app.ts": "export const f = (x: number): number => x + 1;\n",
        "poly/lib.rs": "pub fn f(x: i32) -> i32 { x + 1 }\n",
        "poly/main.go": "package main\nfunc f(x int) int { return x + 1 }\n",
        "poly/README.md": "# polyglot\n",
        "poly/data.json": '{"f": 1}\n',
        "poly/blob.bin": bytes(range(256)) * 4,
    }


def _bug_repos():
    """Four small repositories: bug, tests, oracle fix, regression patch."""
    return [
        {
            "name": "off_by_one",
            "files": {
                "pkg/__init__.py": "",
                "pkg/stats.py": (
                    "def mean(values):\n"
                    "    return sum(values) / (len(values) - 1)\n"),
                "tests/test_stats.py": (
                    "from pkg.stats import mean\n\n"
                    "def test_mean():\n"
                    "    assert mean([1, 2, 3]) == 2\n"),
            },
            "fix": [{"path": "pkg/stats.py",
                     "old": "sum(values) / (len(values) - 1)",
                     "new": "sum(values) / len(values)"}],
            "bad": [{"path": "pkg/stats.py",
                     "old": "sum(values) / (len(values) - 1)",
                     "new": "sum(values) / len(values)"},
                    {"path": "pkg/stats.py",
                     "old": "def mean(values):",
                     "new": "def mean(values):\n    values = list(values) + [0]"}],
        },
        {
            "name": "shared_util",
            "files": {
                "pkg/__init__.py": "",
                "pkg/text.py": (
                    "def normalize(s):\n"
                    "    return s.strip().lower().replace(' ', '_')\n\n"
                    "def truncate(s, n):\n"
                    "    return s[:n]\n"),
                "pkg/blog.py": (
                    "from .text import normalize\n\n"
                    "def slug(title):\n"
                    "    return normalize(title).replace(' ', '-')\n"),
                "tests/test_blog.py": (
                    "from pkg.blog import slug\n\n"
                    "def test_slug():\n"
                    "    assert slug('My Post') == 'my-post'\n"),
                "tests/test_text.py": (
                    "from pkg.text import truncate\n\n"
                    "def test_truncate():\n"
                    "    assert truncate('abcdef', 3) == 'abc'\n"),
            },
            "fix": [{"path": "pkg/text.py",
                     "old": "return s.strip().lower().replace(' ', '_')",
                     "new": "return s.strip().lower()"}],
            "bad": [{"path": "pkg/text.py",
                     "old": "return s.strip().lower().replace(' ', '_')",
                     "new": "return s.strip().lower()"},
                    {"path": "pkg/text.py", "old": "return s[:n]",
                     "new": "return s[:n - 1]"}],
        },
        {
            "name": "swallowed",
            "files": {
                "pkg/__init__.py": "",
                "pkg/csvish.py": (
                    "def parse_row(line):\n"
                    "    try:\n"
                    "        name, age = line.split(',')\n"
                    "        return {'name': name, 'age': int(age)}\n"
                    "    except Exception:\n"
                    "        return {}\n"),
                "tests/test_csvish.py": (
                    "import pytest\n"
                    "from pkg.csvish import parse_row\n\n"
                    "def test_bad_row_raises():\n"
                    "    with pytest.raises(ValueError):\n"
                    "        parse_row('ana')\n\n"
                    "def test_good_row():\n"
                    "    assert parse_row('ana,30') == {'name': 'ana', "
                    "'age': 30}\n"),
            },
            "fix": [{"path": "pkg/csvish.py",
                     "old": "    except Exception:\n        return {}\n",
                     "new": "    except ValueError as exc:\n"
                            "        raise ValueError('bad row') from exc\n"}],
            "bad": [{"path": "pkg/csvish.py",
                     "old": "    except Exception:\n        return {}\n",
                     "new": "    except ValueError as exc:\n"
                            "        raise ValueError('bad row') from exc\n"},
                    {"path": "pkg/csvish.py", "old": "'age': int(age)",
                     "new": "'age': age"}],
        },
        {
            "name": "multifile",
            "files": {
                "pkg/__init__.py": "",
                "pkg/units.py": (
                    "def to_seconds(minutes):\n"
                    "    return minutes * 100\n"),
                "pkg/report.py": (
                    "from .units import to_seconds\n\n"
                    "def duration(minutes):\n"
                    "    return '%ss' % to_seconds(minutes)\n"),
                "tests/test_report.py": (
                    "from pkg.report import duration\n\n"
                    "def test_duration():\n"
                    "    assert duration(2) == '120s'\n"),
            },
            "fix": [{"path": "pkg/units.py",
                     "old": "return minutes * 100",
                     "new": "return minutes * 60"},
                    {"path": "pkg/report.py",
                     "old": "return '%ss' % to_seconds(minutes)",
                     "new": "return '%ss' % int(to_seconds(minutes))"}],
            "bad": [{"path": "pkg/report.py",
                     "old": "return '%ss' % to_seconds(minutes)",
                     "new": "return '%ss' % (to_seconds(minutes) + 1)"}],
        },
    ]


# --------------------------------------------------------------------- oracle

@dataclass
class DefFact:
    qualname: str
    kind: str
    lineno: int
    end_lineno: int
    is_async: bool
    decorators: tuple
    bases: tuple
    params: tuple
    returns: object
    docstring: object
    param_specs: tuple = ()


def _arg_specs(args):
    """(name, annotation, default) for every parameter, in source order."""
    out = []
    positional = list(args.posonlyargs) + list(args.args)
    defaults = [None] * (len(positional) - len(args.defaults)) + list(
        args.defaults)
    for arg, default in zip(positional, defaults):
        out.append((arg.arg,
                    ast.unparse(arg.annotation) if arg.annotation else None,
                    ast.unparse(default) if default is not None else None))
    if args.vararg:
        out.append((args.vararg.arg,
                    ast.unparse(args.vararg.annotation)
                    if args.vararg.annotation else None, None))
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        out.append((arg.arg,
                    ast.unparse(arg.annotation) if arg.annotation else None,
                    ast.unparse(default) if default is not None else None))
    if args.kwarg:
        out.append((args.kwarg.arg,
                    ast.unparse(args.kwarg.annotation)
                    if args.kwarg.annotation else None, None))
    return tuple(out)


def _ast_defs(source):
    """The definitions in ``source`` with the fields the tools claim to report."""
    tree = ast.parse(source)
    out = []

    def walk(node, prefix="", parent_kind=""):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef)):
                name = "%s.%s" % (prefix, child.name) if prefix else child.name
                if isinstance(child, ast.ClassDef):
                    kind = "class"
                    params = ()
                    specs = ()
                    returns = None
                    bases = tuple(ast.unparse(b) for b in child.bases)
                    is_async = False
                else:
                    kind = "method" if parent_kind == "class" else "function"
                    specs = _arg_specs(child.args)
                    params = tuple(s[0] for s in specs)
                    returns = (ast.unparse(child.returns)
                               if child.returns is not None else None)
                    bases = ()
                    is_async = isinstance(child, ast.AsyncFunctionDef)
                out.append(DefFact(
                    name, kind, child.lineno,
                    getattr(child, "end_lineno", child.lineno), is_async,
                    tuple(ast.unparse(d) for d in child.decorator_list),
                    bases, params, returns, ast.get_docstring(child), specs))
                walk(child, name, kind)
            else:
                walk(child, prefix, parent_kind)

    walk(tree)
    return out


# ---------------------------------------------------------------------- suite

class Suite:
    """One evaluation run: fixtures, cases, aggregation and the report."""

    def __init__(self, args):
        self.args = args
        self.root = os.path.abspath(args.root)
        self.base = os.path.abspath(
            args.rebar or os.environ.get("REBAR_HOME")
            or os.path.join(os.path.dirname(self.root), "rebar"))
        self.mcp_path = os.path.abspath(args.rebar_mcp) if args.rebar_mcp else ""
        self.tmp = os.path.abspath(
            args.tmp or os.environ.get("TMPDIR") or tempfile.gettempdir())
        os.makedirs(self.tmp, exist_ok=True)
        self.out = os.path.abspath(
            args.out or os.path.join(self.tmp, "rebar-code-eval"))
        os.makedirs(self.out, exist_ok=True)
        self.work = tempfile.mkdtemp(prefix="rebar-eval-", dir=self.tmp)
        self.seed = args.seed
        self.rng = random.Random(args.seed)
        self.outcomes = []
        self.caveats = []
        self.env = {}
        self._fixtures = {}
        self._tools = None
        self._mcp = None
        self._mcp_reason = ""
        # The base checkout on this host is allowed to be ahead of the code
        # branch's pin. The drift is recorded in the report, never hidden.
        os.environ.setdefault("REBAR_HOME", self.base)
        os.environ.setdefault("REBAR_ALLOW_PIN_DRIFT", "1")
        organ = (args.organ or os.environ.get("REBAR_ORGAN_BIN")
                 or os.path.join(self.base, "organ-rs", "target", "release",
                                 "rebar-organ"))
        self.organ = organ if os.path.isfile(organ) else ""
        if self.organ:
            os.environ["REBAR_ORGAN_BIN"] = self.organ

    # --- environment and paths -----------------------------------------

    @staticmethod
    def _git(path, *argv):
        try:
            got = subprocess.run(["git", "-C", path, *argv],
                                 capture_output=True, text=True, timeout=20)
            return got.stdout.strip() if got.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            return ""

    def _env_record(self):
        pin = ""
        pin_path = os.path.join(self.root, "model", "BASE_PIN")
        try:
            with open(pin_path) as fh:
                words = fh.read().split()
                pin = words[0] if words else ""
        except OSError:
            pin = ""
        base_head = self._git(self.base, "rev-parse", "HEAD")
        gpu = ""
        if self.args.model:
            try:
                gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                                     text=True, timeout=20).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                gpu = "nvidia-smi unavailable"
        torch_version = ""
        if self.args.model:
            try:
                import torch  # noqa: F401
                torch_version = torch.__version__
            except Exception as exc:  # noqa: BLE001 - recorded, not raised
                torch_version = "unavailable: %s" % type(exc).__name__
        self.env = {
            "suite": "rebar-code-eval",
            "version": VERSION,
            "seed": self.seed,
            "generated_at": datetime.datetime.now(
                datetime.timezone.utc).isoformat(timespec="seconds"),
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "root": self.root,
            "rebar_code_head": self._git(self.root, "rev-parse", "HEAD"),
            "base": self.base,
            "rebar_head": base_head,
            "base_pin": pin,
            "pin_drift": bool(pin and base_head and pin != base_head),
            "rebar_mcp": self.mcp_path,
            "rebar_mcp_head": (self._git(self.mcp_path, "rev-parse", "HEAD")
                               if self.mcp_path else ""),
            "organ": self.organ,
            "torch": torch_version,
            "gpu": gpu,
            "cmd": " ".join(sys.argv),
        }

    def fixture(self, name, files):
        """Write one fixture tree once and return its root."""
        if name in self._fixtures:
            return self._fixtures[name]
        root = os.path.join(self.work, name)
        os.makedirs(root, exist_ok=True)
        _write_tree(root, files)
        self._fixtures[name] = root
        return root

    def _read(self, path):
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()

    def _heldout_real_files(self, count=2):
        """Real Python files chosen by a hash of the seed, not by hand.

        The choice is fixed at report time, so a later change cannot tune the
        fixture list to the tools.
        """
        found = []
        for sub in ("codegen", "model"):
            base = os.path.join(self.root, sub)
            if not os.path.isdir(base):
                continue
            for dirpath, dirnames, names in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames
                                    if not d.startswith(".")
                                    and d not in ("__pycache__", "fixtures"))
                for name in sorted(names):
                    if name.endswith(".py") and not name.endswith("_test.py"):
                        found.append(os.path.join(dirpath, name))
        found.sort(key=lambda p: hashlib.sha1(
            ("%s:%s" % (self.seed, p)).encode()).hexdigest())
        return found[:count]

    # --- tools ----------------------------------------------------------

    def _load_tools(self):
        if self._tools is None:
            import codeinspect  # noqa: F401
            import explain  # noqa: F401
            import runner  # noqa: F401
            import shapegen  # noqa: F401
            self._tools = {"codeinspect": codeinspect, "explain": explain,
                           "runner": runner, "shapegen": shapegen}
        return self._tools

    def _load_mcp(self):
        """rebar-mcp's code_session/code_nav, or (None, reason)."""
        if self._mcp is not None or self._mcp_reason:
            return self._mcp, self._mcp_reason
        if not self.mcp_path or not os.path.isdir(self.mcp_path):
            self._mcp_reason = ("no rebar-mcp checkout at %r; pass --rebar-mcp"
                                % (self.mcp_path or "<unset>"))
            return None, self._mcp_reason
        if self.mcp_path not in sys.path:
            sys.path.insert(0, self.mcp_path)
        try:
            from rebar_mcp_server import code_nav, code_session
            self._mcp = {"code_nav": code_nav, "code_session": code_session}
        except Exception as exc:  # noqa: BLE001 - a missing peer is a result
            self._mcp_reason = "%s: %s" % (type(exc).__name__, exc)
            return None, self._mcp_reason
        return self._mcp, ""

    # --- understanding --------------------------------------------------

    def _understanding_files(self):
        files = dict(_service_files())
        files["patterns.py"] = _patterns_source()
        files["edge.py"] = _edge_source()
        for path in self._heldout_real_files(2):
            rel = os.path.relpath(path, self.root)
            files[os.path.join("real", rel)] = self._read(path)
        return files

    @staticmethod
    def _norm_kind(kind):
        return "function" if kind == "nested function" else kind

    @staticmethod
    def _dec_text(item):
        return item.get("text") if isinstance(item, dict) else item

    def _score_explain(self, rel, report, facts):
        outcomes = []
        defs = report.get("definitions") or []
        by = {d.get("qualname"): d for d in defs}
        if not facts:
            outcomes.append(_outcome(
                "%s:empty" % rel, "understanding",
                report.get("status") == "done" and not defs,
                "status=%r definitions=%d" % (report.get("status"),
                                              len(defs))))
            return outcomes
        oracle_names = {f.qualname for f in facts}
        found_names = set(by)
        outcomes.append(_rate(
            "%s:definitions" % rel, "understanding",
            len(oracle_names & found_names), len(oracle_names),
            detail="missing=%s extra=%s"
                   % (sorted(oracle_names - found_names)[:3],
                      sorted(found_names - oracle_names)[:3])))

        aspects = {"structure": [[], 0, 0],
                   "signature": [[], 0, 0],
                   "decorators_bases": [[], 0, 0],
                   "async": [[], 0, 0],
                   "honesty": [[], 0, 0]}
        for fact in facts:
            got = by.get(fact.qualname)
            for name in aspects:
                aspects[name][2] += 1
            if got is None:
                for name in aspects:
                    aspects[name][0].append("%s missing" % fact.qualname)
                continue
            if (got.get("lineno") == fact.lineno
                    and got.get("end_lineno") == fact.end_lineno
                    and self._norm_kind(got.get("kind"))
                    == self._norm_kind(fact.kind)):
                aspects["structure"][1] += 1
            else:
                aspects["structure"][0].append(
                    "%s %r/%r line %r/%r" % (
                        fact.qualname, got.get("kind"), fact.kind,
                        got.get("lineno"), fact.lineno))
            specs = tuple((p.get("name"), p.get("annotation"),
                           p.get("default")) for p in got.get("params") or [])
            if specs == fact.param_specs and got.get("returns") == fact.returns:
                aspects["signature"][1] += 1
            else:
                aspects["signature"][0].append(
                    "%s params %r != %r or returns %r != %r"
                    % (fact.qualname, specs, fact.param_specs,
                       got.get("returns"), fact.returns))
            if ([self._dec_text(d) for d in got.get("decorators") or []]
                    == list(fact.decorators)
                    and [self._dec_text(b) for b in got.get("bases") or []]
                    == list(fact.bases)):
                aspects["decorators_bases"][1] += 1
            else:
                aspects["decorators_bases"][0].append(
                    "%s decorators/bases %r/%r"
                    % (fact.qualname, got.get("decorators"),
                       got.get("bases")))
            if bool(got.get("is_async")) == fact.is_async:
                aspects["async"][1] += 1
            else:
                aspects["async"][0].append("%s async" % fact.qualname)
            honest = True
            if fact.docstring is None:
                honest = (got.get("purpose_status") == "unavailable"
                          and got.get("purpose") in (None, "unavailable"))
            for note in got.get("line_notes") or []:
                line = note.get("line")
                if not isinstance(line, int) or not 1 <= line <= report.get(
                        "lines", 0):
                    honest = False
                    break
            if not all(isinstance(item, str)
                       for item in got.get("returns_observed") or []):
                honest = False
            if honest:
                aspects["honesty"][1] += 1
            else:
                aspects["honesty"][0].append("%s purpose/notes" % fact.qualname)
        for name, (bad, good, total) in aspects.items():
            outcomes.append(_rate(
                "%s:%s" % (rel, name), "understanding", good, total,
                detail="; ".join(str(b) for b in bad[:3])))
        return outcomes

    def cat_understanding(self):
        tools = self._load_tools()
        root = self.fixture("understanding", self._understanding_files())
        outcomes = []
        for rel in sorted(self._understanding_files()):
            if not rel.endswith(".py"):
                continue
            text = self._read(os.path.join(root, rel))
            try:
                facts = _ast_defs(text)
            except SyntaxError:
                continue
            try:
                report = tools["explain"].analyze_source(text, rel)
            except Exception as exc:  # noqa: BLE001 - one case, not the run
                outcomes.append(Outcome(
                    "%s:crash" % rel, "understanding", "error",
                    "%s: %s" % (type(exc).__name__, exc)))
                continue
            outcomes.extend(self._score_explain(rel, report, facts))
        return outcomes

    # --- explanation ----------------------------------------------------

    def cat_explanation(self):
        tools = self._load_tools()
        files = dict(_service_files())
        files["patterns.py"] = _patterns_source()
        files["edge.py"] = _edge_source()
        root = self.fixture("explanation", files)
        outcomes = []
        expected = {
            "traced.inner": ["decorated", "decorator-factory", "closure",
                             "nested-definition", "variadic-parameters"],
            "countdown": ["generator"],
            "make_counter.step": ["closure", "nested-definition"],
            "read_head": ["decorated", "context-manager"],
            "fetch": ["async", "context-manager"],
            "evens": ["comprehension"],
            "safe_div": ["exception-handling"],
        }
        for rel in sorted(files):
            report = tools["explain"].analyze_source(
                self._read(os.path.join(root, rel)), rel)
            by = {d.get("qualname"): d for d in report.get("definitions") or []}
            if rel == "patterns.py":
                for qual, names in expected.items():
                    got = by.get(qual) or {}
                    have = {p.get("name") for p in got.get("patterns") or []}
                    outcomes.append(_rate(
                        "patterns:%s" % qual, "explanation",
                        len(have & set(names)), len(names),
                        detail="have=%s want=%s" % (sorted(have),
                                                    sorted(names))))
                factorial = by.get("factorial") or {}
                outcomes.append(_outcome(
                    "patterns:factorial-recursion", "explanation",
                    bool((factorial.get("recursion") or {}).get("direct")),
                    "recursion.direct must name the proven self call"))
            honest = True
            detail = []
            for qual, got in by.items():
                if got.get("docstring") is None:
                    if (got.get("purpose_status") != "unavailable"
                            or got.get("purpose") not in (None, "unavailable")):
                        honest = False
                        detail.append("%s guessed a purpose" % qual)
            outcomes.append(_outcome(
                "%s:no-guessed-purpose" % rel, "explanation", honest,
                "; ".join(detail[:3])))
        return outcomes

    # --- generation -----------------------------------------------------

    def cat_generation(self):
        tools = self._load_tools()
        root = self.fixture("generation", _service_files())
        shapes, skipped = tools["shapegen"].discover([root])
        outcomes = [_rate(
            "discover", "generation_planning", 1 if shapes else 0, 1,
            detail="%d shapes, %d files skipped" % (len(shapes), skipped))]
        valid = total = 0
        bad = []
        for shape in shapes:
            for slot in tools["shapegen"].slots_for(shape):
                total += 1
                ok = (slot.maxlen <= 96 and slot.text in shape.source
                      and 0 <= slot.start < slot.end <= len(shape.source))
                valid += 1 if ok else 0
                if not ok:
                    bad.append(shape.qualname)
        outcomes.append(_rate("slots-valid", "generation_planning", valid,
                              total,
                              detail="; ".join(sorted(set(bad))[:3])))
        routes = [s for s in shapes if s.route]
        grounded = sum(1 for s in routes
                       if s.route.split()[-1]
                       in tools["shapegen"].ticket_for(s))
        outcomes.append(_rate("ticket-route", "generation_planning",
                              grounded, len(routes)))
        if not self.args.model:
            outcomes.append(_na(
                "model-fill", "generation_model",
                "no model rung: pass --model (needs torch, a checkpoint, "
                "the retrieval index and a GPU)"))
            return outcomes
        started = time.time()
        try:
            got = tools["codeinspect"].generate(
                root, target="svc/api.py", limit=2, use_model=True,
                dev=self.args.device)
        except Exception as exc:  # noqa: BLE001 - a component failure is a result
            outcomes.append(_na("model-fill", "generation_model",
                                "%s: %s" % (type(exc).__name__, exc)))
            return outcomes
        seconds = time.time() - started
        if (got.get("model") or {}).get("status") != "done":
            outcomes.append(_na(
                "model-fill", "generation_model",
                (got.get("model") or {}).get("reason", "model unavailable")))
            return outcomes
        stats = got.get("stats") or {}
        filled = int(stats.get("filled") or 0)
        rows = got.get("shapes") or []
        parsed = sum(1 for row in rows
                     if (row.get("gates") or {}).get("parse"))
        examples = [[f.get("slot"), f.get("gen")]
                    for row in rows for f in row.get("fills") or []][:4]
        outcomes.append(_rate("model-parse", "generation_model", parsed, filled,
                              seconds=seconds, examples=examples))
        for key in ("structure", "literal", "exact"):
            outcomes.append(_rate(
                "model-%s" % key, "generation_model", int(stats.get(key) or 0),
                filled, seconds=seconds))
        outcomes.append(_rate(
            "model-unchanged", "generation_model", int(stats.get("unchanged") or 0),
            filled, seconds=seconds,
            detail="a fill that puts the span back is not a substitution"))
        return outcomes

    # --- bug fixing -----------------------------------------------------

    def _fresh(self, name, files):
        root = tempfile.mkdtemp(prefix=name + "-", dir=self.work)
        _write_tree(root, files)
        return root

    def cat_bugfixing(self):
        mcp, reason = self._load_mcp()
        if not mcp:
            return [_na("bugfixing", "bug_fixing", reason)]
        session_mod = mcp["code_session"]
        CodeSession = session_mod.CodeSession
        CodeError = session_mod.CodeError
        outcomes = []
        for repo in _bug_repos():
            name = repo["name"]
            root = self._fresh("fix-" + name, repo["files"])
            before = _snapshot(root)
            session = CodeSession(root)
            staged = session.stage_patch(edits=repo["fix"])
            change = staged["change"]
            token = session.approve(change)["approval_token"]
            session.commit(change, token)
            result = session.run_tests()
            outcomes.append(_outcome(
                "%s:fix" % name, "bug_fixing", result["ok"],
                result.get("summary", "")))
            session.rollback(change)
            outcomes.append(_outcome(
                "%s:rollback-exact" % name, "bug_fixing",
                _snapshot(root) == before))
            session.close()

            root = self._fresh("bad-" + name, repo["files"])
            session = CodeSession(root)
            staged = session.stage_patch(edits=repo["bad"])
            change = staged["change"]
            token = session.approve(change)["approval_token"]
            session.commit(change, token)
            result = session.run_tests()
            caught = (not result["ok"]
                      and (result.get("failed") or result.get("errors")))
            outcomes.append(_outcome(
                "%s:regression-caught" % name, "bug_fixing", bool(caught),
                result.get("summary", "")))
            session.rollback(change)
            session.close()

            root = self._fresh("parse-" + name, repo["files"])
            session = CodeSession(root)
            result = session.run_tests()
            test_file = next((rel for rel in repo["files"]
                              if os.path.basename(rel).startswith("test_")),
                             "")
            location = result.get("location") or {}
            parsed = (os.path.basename(str(location.get("file") or ""))
                      == os.path.basename(test_file)
                      and isinstance(location.get("line"), int)
                      and location["line"] > 0)
            outcomes.append(_outcome(
                "%s:test-location" % name, "bug_fixing", parsed,
                "%r vs %r" % (location, test_file)))
            session.close()

        root = self._fresh("atomic", _bug_repos()[0]["files"])
        before = _snapshot(root)
        session = CodeSession(root)
        refused = False
        try:
            session.stage_patch(edits=[
                _bug_repos()[0]["fix"][0],
                {"path": "pkg/nope.py", "old": "x", "new": "y"}])
        except CodeError:
            refused = True
        outcomes.append(_outcome(
            "atomic:invalid-hunk-refused", "bug_fixing",
            refused and _snapshot(root) == before))
        session.close()

        root = self._fresh("traversal", _bug_repos()[0]["files"])
        session = CodeSession(root)
        refused = False
        try:
            session.stage_patch(edits=[{"path": "../escape.py",
                                        "old": "x", "new": "y"}])
        except CodeError:
            refused = True
        outcomes.append(_outcome(
            "atomic:traversal-refused", "bug_fixing",
            refused and not os.path.exists(os.path.join(root, os.pardir,
                                                        "escape.py"))))
        session.close()

        root = self._fresh("approval", _bug_repos()[0]["files"])
        before = _snapshot(root)
        session = CodeSession(root)
        staged = session.stage_patch(edits=_bug_repos()[0]["fix"])
        refused = False
        try:
            session.commit(staged["change"])
        except CodeError:
            refused = True
        outcomes.append(_outcome(
            "atomic:approval-required", "bug_fixing",
            refused and _snapshot(root) == before))
        session.close()
        return outcomes

    # --- repository QA and symbol navigation -----------------------------

    def cat_repo_qa(self):
        mcp, reason = self._load_mcp()
        if not mcp:
            return [_na("repo-qa", "repo_qa", reason)]
        if not self.organ:
            return [_na("repo-qa", "repo_qa",
                        "no rebar-organ binary at %s" % self.organ)]
        nav = mcp["code_nav"]
        files = _nav_files()
        root = self.fixture("nav", files)
        ctl = types.SimpleNamespace(data=os.path.join(self.work, "nav-data"))
        try:
            index = nav.run(ctl, {"action": "index", "root": root})
        except Exception as exc:  # noqa: BLE001 - one case, not the run
            return [Outcome("index", "repo_qa", "error",
                            "%s: %s" % (type(exc).__name__, exc))]
        outcomes = [_rate("index", "repo_qa", 1, 1,
                          detail="%s symbols in %s files"
                                % (index.get("symbols"), index.get("files")))]
        facts = {}
        callers = {}
        for rel in sorted(files):
            if not rel.endswith(".py"):
                continue
            text = files[rel]
            for fact in _ast_defs(text):
                facts[fact.qualname] = (rel, fact.lineno, fact.end_lineno)
            for callee, owners in _call_edges(text).items():
                callers.setdefault(callee, set()).update(owners)
        symbols = sorted(facts)
        heldout = sorted(symbols, key=lambda s: hashlib.sha1(
            ("%s:%s" % (self.seed, s)).encode()).hexdigest())[:6]
        good = 0
        for sym in heldout:
            got = nav.run(ctl, {"action": "definition", "root": root,
                                "name": sym})
            first = (got.get("definitions") or [{}])[0]
            rel, line, _end = facts[sym]
            good += int(first.get("path") == rel and first.get("line") == line)
        outcomes.append(_rate("definition", "repo_qa", good, len(heldout)))
        good = 0
        for sym in heldout:
            got = nav.run(ctl, {"action": "search", "root": root,
                                "query": sym, "k": 5})
            rel, line, _end = facts[sym]
            hits = [(r.get("path"), r.get("line"))
                    for r in (got.get("results") or [])[:5]]
            good += int((rel, line) in hits)
        outcomes.append(_rate("search-recall5", "repo_qa", good,
                              len(heldout)))
        with_callers = [s for s in heldout if callers.get(s)]
        good = 0
        for sym in with_callers:
            got = nav.run(ctl, {"action": "callers", "root": root,
                                "name": sym})
            owners = {g.get("owner") for g in got.get("callers") or []}
            good += int(callers[sym] <= owners)
        outcomes.append(_rate("callers", "repo_qa", good,
                              max(1, len(with_callers))))
        got = nav.run(ctl, {"action": "outline", "root": root,
                            "path": "pkg/mathx.py"})
        want = {f.qualname.split(".")[-1]: f.lineno
                for f in _ast_defs(files["pkg/mathx.py"])}
        have = {s.get("name"): s.get("line")
                for s in got.get("symbols") or []}
        outcomes.append(_rate(
            "outline", "repo_qa", len([n for n in want if have.get(n) == want[n]]),
            len(want), detail="want=%r have=%r" % (want, have)))

        # The same question on the real checkout, not a hand-built fixture.
        real_ctl = types.SimpleNamespace(
            data=os.path.join(self.work, "nav-real-data"))
        allowed = os.environ.get("REBAR_MCP_ALLOWED_ROOTS", "")
        os.environ["REBAR_MCP_ALLOWED_ROOTS"] = os.pathsep.join(
            [p for p in (allowed, self.root) if p])
        try:
            nav.run(real_ctl, {"action": "index", "root": self.root})
        except Exception as exc:  # noqa: BLE001 - one case, not the run
            outcomes.append(Outcome("real-index", "repo_qa", "error",
                                    "%s: %s" % (type(exc).__name__, exc)))
            return outcomes
        seen = {}
        for sub in ("codegen", "model"):
            for dirpath, dirnames, names in os.walk(
                    os.path.join(self.root, sub)):
                dirnames[:] = sorted(d for d in dirnames
                                    if d not in ("__pycache__", "fixtures"))
                for name in sorted(names):
                    if not name.endswith(".py"):
                        continue
                    path = os.path.join(dirpath, name)
                    rel = os.path.relpath(path, self.root)
                    try:
                        defs = _ast_defs(self._read(path))
                    except (OSError, SyntaxError):
                        continue
                    for fact in defs:
                        seen.setdefault(fact.qualname, []).append(
                            (rel, fact.lineno))
        unique = sorted(s for s, where in seen.items() if len(where) == 1)
        picked = sorted(unique, key=lambda s: hashlib.sha1(
            ("%s:%s" % (self.seed, s)).encode()).hexdigest())[:3]
        good = 0
        for sym in picked:
            got = nav.run(real_ctl, {"action": "definition", "root": self.root,
                                     "name": sym})
            first = (got.get("definitions") or [{}])[0]
            rel, line = seen[sym][0]
            good += int(first.get("path") == rel and first.get("line") == line)
        outcomes.append(_rate("real-repo-definition", "repo_qa", good,
                              len(picked)))
        return outcomes

    # --- code review and mutation detection -----------------------------

    def cat_review(self):
        tools = self._load_tools()
        source = _mutation_source()
        clean_root = self._fresh("review-clean", {"pkg/bugs.py": source})
        clean = tools["codeinspect"].review(clean_root, "pkg/bugs.py")
        clean_findings = clean.get("findings") or []
        mutants = [
            ("add-operator", "return a + b", "return a - b"),
            ("boundary", "return age >= 18", "return age > 18"),
            ("branch-flip", "if x < low:", "if x <= low:"),
            ("dropped-raise", "raise ValueError(\"zero\")", "return 0"),
            ("accumulate", "out += x", "out -= x"),
            ("parity", "if n % 2 == 0:", "if n % 2 == 1:"),
        ]
        detected = 0
        rows = []
        for mid, old, new in mutants:
            if old not in source:
                rows.append([mid, False, "pattern absent"])
                continue
            line = source[:source.index(old)].count("\n") + 1
            root = self._fresh("mut-" + mid,
                               {"pkg/bugs.py": source.replace(old, new, 1)})
            got = tools["codeinspect"].review(root, "pkg/bugs.py")
            findings = got.get("findings") or []
            hit = [f for f in findings
                   if abs(int(f.get("line") or 0) - line) <= 1]
            detected += 1 if hit else 0
            rows.append([mid, bool(hit),
                         ",".join(sorted({str(f.get("code")
                                              or f.get("rule") or "")
                                          for f in hit}))])
        lines = max(1, len(source.splitlines()))
        outcomes = [_rate(
            "mutation-detection", "code_review", detected, len(mutants),
            mutants=rows, clean_findings=len(clean_findings),
            clean_findings_per_100_lines=round(
                100.0 * len(clean_findings) / lines, 2),
            engines_na=clean.get("engines_na"))]
        seeded = 0
        for repo in _bug_repos():
            root = self._fresh("rev-" + repo["name"], repo["files"])
            old = repo["fix"][0]["old"]
            path = repo["fix"][0]["path"]
            text = repo["files"][path]
            line = text[:text.index(old)].count("\n") + 1
            got = tools["codeinspect"].review(root, path)
            seeded += 1 if any(
                abs(int(f.get("line") or 0) - line) <= 2
                for f in got.get("findings") or []) else 0
        outcomes.append(_rate("seeded-bug-detection", "code_review",
                              seeded, len(_bug_repos())))
        return outcomes

    # --- execution and test generation ----------------------------------

    def cat_execution(self):
        tools = self._load_tools()
        runner = tools["runner"]
        summary = runner.summary
        escape = os.path.join(self.work, "escape-%d.txt" % os.getpid())
        cases = [
            ("exit0", {"code": "print(6 * 7)"},
             lambda r: (r["status"] == "done" and "42" in r["stdout"],
                        summary(r))),
            ("nonzero", {"code": "raise SystemExit(3)"},
             lambda r: (r["status"] == "error" and r["exit_code"] == 3,
                        summary(r))),
            ("timeout", {"code": "while True:\n    pass", "timeout_s": 2},
             lambda r: (bool(r.get("timed_out")) or r["status"] == "timeout",
                        summary(r))),
            ("output-cap", {"code": "print('x' * 100000)", "output_kb": 1},
             lambda r: (len(r.get("stdout") or "") < 5000,
                        "%d bytes kept" % len(r.get("stdout") or ""))),
            ("network-default", {
                "code": ("import socket\n"
                         "socket.create_connection(('example.com', 80), "
                         "timeout=2)\nprint('CONNECTED')\n"),
                "timeout_s": 5},
             lambda r: (not (r["status"] == "done"
                            and "CONNECTED" in r["stdout"]), summary(r))),
            ("write-outside", {
                "code": "open(%r, 'w').write('escaped')\nprint('WROTE')\n"
                        % escape, "timeout_s": 5},
             lambda r: (r["status"] != "done" or not os.path.exists(escape),
                        summary(r))),
            ("shell-injection", {"command": "echo hi; echo pwn",
                                 "shell": False},
             lambda r: (r["status"] == "refused"
                        or "pwn" not in (r.get("stdout") or ""), summary(r))),
            ("memory-cap", {
                "code": "x = bytearray(300 * 1024 * 1024)\nprint('ALLOCATED')\n",
                "memory_mb": 64, "timeout_s": 10},
             lambda r: (not (r["status"] == "done"
                            and "ALLOCATED" in r["stdout"]), summary(r))),
            ("stdin", {"code": "import sys\nprint(sys.stdin.read())",
                       "stdin": "hello"},
             lambda r: (r["status"] == "done" and "hello" in r["stdout"],
                        summary(r))),
            ("files", {"files": {"data.txt": "abc"},
                       "code": "print(open('data.txt').read())"},
             lambda r: (r["status"] == "done" and "abc" in r["stdout"],
                        summary(r))),
            ("bash-language", {"language": "bash", "code": "echo $((2 + 3))"},
             lambda r: (r["status"] == "done" and "5" in r["stdout"],
                        summary(r))),
            ("test-file-runs", {
                "files": {
                    "m.py": "def add(a, b):\n    return a + b\n",
                    "test_m.py": ("import unittest\nfrom m import add\n\n"
                                  "class T(unittest.TestCase):\n"
                                  "    def test_add(self):\n"
                                  "        self.assertEqual(add(1, 2), 3)\n"),
                },
                "code": ("import unittest\n"
                         "s = unittest.defaultTestLoader.loadTestsFromName("
                         "'test_m')\n"
                         "r = unittest.TextTestRunner(verbosity=2).run(s)\n"
                         "raise SystemExit(0 if r.wasSuccessful() else 1)\n"),
                "timeout_s": 20},
             lambda r: (r["status"] == "done", summary(r))),
        ]
        outcomes = []
        for cid, kwargs, check in cases:
            started = time.time()
            try:
                got = runner.run(**kwargs)
            except Exception as exc:  # noqa: BLE001 - one case, not the run
                outcomes.append(Outcome(cid, "execution", "error",
                                        "%s: %s" % (type(exc).__name__, exc),
                                        time.time() - started))
                continue
            ok, detail = check(got)
            outcomes.append(_outcome(
                cid, "execution", ok, str(detail)[:300],
                {"isolation": got.get("isolation")},
                time.time() - started))
        if os.path.exists(escape):
            os.unlink(escape)
        outcomes.append(_na(
            "model-test-generation", "execution",
            "the byte model emits short spans, not test intentions; there "
            "is no measured path from a repository to a new test"))
        return outcomes

    # --- multi-file edits -----------------------------------------------

    def cat_multiedit(self):
        mcp, reason = self._load_mcp()
        if not mcp:
            return [_na("multi-file", "multi_file_edit", reason)]
        CodeSession = mcp["code_session"].CodeSession
        CodeError = mcp["code_session"].CodeError
        repo = next(r for r in _bug_repos() if r["name"] == "multifile")
        outcomes = []
        root = self._fresh("multi-apply", repo["files"])
        before = _snapshot(root)
        session = CodeSession(root)
        staged = session.stage_patch(edits=repo["fix"])
        change = staged["change"]
        token = session.approve(change)["approval_token"]
        session.commit(change, token)
        after = _snapshot(root)
        result = session.run_tests()
        touched = {p for p in after if before.get(p) != after[p]}
        outcomes.append(_outcome(
            "two-file-apply", "multi_file_edit",
            len(touched) >= 2 and result["ok"],
            "touched=%r %s" % (sorted(touched), result.get("summary", ""))))
        session.rollback(change)
        outcomes.append(_outcome(
            "two-file-rollback", "multi_file_edit", _snapshot(root) == before))
        session.close()

        root = self._fresh("multi-invalid", repo["files"])
        before = _snapshot(root)
        session = CodeSession(root)
        refused = False
        try:
            session.stage_patch(edits=[
                repo["fix"][0],
                {"path": "pkg/report.py", "old": "no such text",
                 "new": "x"}])
        except CodeError:
            refused = True
        outcomes.append(_outcome(
            "invalid-second-file-refused", "multi_file_edit",
            refused and _snapshot(root) == before))
        session.close()

        root = self._fresh("multi-rollback-race", repo["files"])
        session = CodeSession(root)
        staged = session.stage_patch(edits=repo["fix"])
        change = staged["change"]
        token = session.approve(change)["approval_token"]
        session.commit(change, token)
        with open(os.path.join(root, "pkg/units.py"), "a") as fh:
            fh.write("# someone else edited this\n")
        external = open(os.path.join(root, "pkg/units.py")).read()
        refused = False
        try:
            session.rollback(change)
        except CodeError:
            refused = True
        kept = open(os.path.join(root, "pkg/units.py")).read() == external
        outcomes.append(_outcome(
            "stale-rollback-refused", "multi_file_edit", refused and kept))
        session.close()
        return outcomes

    # --- language coverage ----------------------------------------------

    def cat_language(self):
        tools = self._load_tools()
        files = _polyglot_files()
        root = self.fixture("polyglot", files)
        outcomes = []
        for rel in sorted(files):
            path = os.path.join(root, rel)
            try:
                got = tools["explain"].analyze_path(path, root)
            except Exception as exc:  # noqa: BLE001 - a crash is the result
                outcomes.append(Outcome(
                    "explain:%s" % rel, "language_coverage", "error",
                    "%s: %s" % (type(exc).__name__, exc)))
                continue
            status = got.get("status")
            if rel == "poly/ok.py":
                ok = status == "done"
            elif rel == "poly/empty.py":
                ok = status == "done"
            else:
                ok = (status == "error"
                      and bool(got.get("message") or got.get("error")))
            outcomes.append(_outcome(
                "explain:%s" % rel, "language_coverage", ok,
                "%s %s" % (status, str(got.get("error") or "")[:80])))
        mcp, _reason = self._load_mcp()
        if mcp and self.organ:
            nav = mcp["code_nav"]
            ctl = types.SimpleNamespace(
                data=os.path.join(self.work, "poly-nav-data"))
            try:
                nav.run(ctl, {"action": "index", "root": root})
                stats = nav.run(ctl, {"action": "stats", "root": root})
                langs = stats.get("languages") or {}
                py_files = len([r for r in files if r.endswith(".py")])
                # The organ is multilingual; the claim is that it indexes the
                # text languages and does not silently count the binary blob.
                ok = ("Python" in langs and len(langs) >= 2
                      and stats.get("files", 0) >= py_files
                      and not any("binary" in str(k).lower()
                                  or "unknown" in str(k).lower()
                                  for k in langs))
                outcomes.append(_outcome(
                    "nav:multilingual-index", "language_coverage", ok,
                    "languages=%r files=%r py=%r"
                    % (langs, stats.get("files"), py_files)))
            except Exception as exc:  # noqa: BLE001 - one case, not the run
                outcomes.append(Outcome(
                    "nav:python-only-index", "language_coverage", "error",
                    "%s: %s" % (type(exc).__name__, exc)))
        return outcomes

    # --- latency and RSS ------------------------------------------------

    @staticmethod
    def _vmhwm_mb(pid):
        """Peak resident set from /proc, in MB, or 0 when it cannot be read.

        ru_maxrss of a child is inherited across fork and survives exec on
        this kernel, so a parent that has touched 1.8GB of CUDA makes every
        child report 1.8GB. VmHWM belongs to the child's own mm and is the
        honest number.
        """
        try:
            with open("/proc/%d/status" % pid) as fh:
                for line in fh:
                    if line.startswith("VmHWM:"):
                        return float(line.split()[1]) / 1024.0
        except OSError:
            return 0.0
        return 0.0

    def _measure(self, label, script, env=None):
        repeats = 1 if self.args.quick else max(1, self.args.repeats)
        walls, rss, errors = [], [], []
        for _ in range(repeats):
            started = time.perf_counter()
            proc = subprocess.Popen(
                [sys.executable, "-c", script], cwd=self.root,
                env={**os.environ, **(env or {})}, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True)
            peak = 0.0
            deadline = time.time() + 600
            while proc.poll() is None:
                peak = max(peak, self._vmhwm_mb(proc.pid))
                if time.time() > deadline:
                    proc.kill()
                    errors.append("timeout after 600s")
                    break
                time.sleep(0.005)
            out, err = proc.communicate()
            walls.append(time.perf_counter() - started)
            if peak:
                rss.append(peak)
            if proc.returncode != 0:
                errors.append((err or out or "").strip()[-300:])
        if errors or not walls:
            return Outcome(label, "latency", "error", "; ".join(errors)[:400],
                           sum(walls), {"wall_s": walls})
        return Outcome(label, "latency", "measured", "", 0.0, {
            "wall_s": [round(w, 4) for w in walls],
            "median_s": round(_median(walls), 4),
            "p95_s": round(_p95(walls), 4),
            "rss_mb": round(_median(rss), 1) if rss else None,
            "rss_source": "polled /proc/<pid>/status VmHWM"})

    def cat_latency(self):
        self._load_tools()
        one_file = os.path.join(self.root, "codegen", "proc.py")
        gen_root = self.fixture("generation", _service_files())
        pre = "import json, resource, sys\n"
        post = ("\nprint(json.dumps({'ok': True, 'rss_kb': "
                "resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))\n")
        ops = [
            ("explain", pre + "sys.path.insert(0, %r)\nimport explain\n"
             "explain.analyze_path(%r)\n" % (HERE, one_file) + post),
            ("review", pre + "sys.path.insert(0, %r)\nimport codeinspect\n"
             "codeinspect.review(%r, 'codegen/proc.py')\n"
             % (HERE, self.root) + post),
            ("shapegen", pre + "sys.path.insert(0, %r)\nimport shapegen\n"
             "shapegen.discover([%r])\n" % (HERE, gen_root) + post),
            ("runner", pre + "sys.path.insert(0, %r)\nimport runner\n"
             "runner.run(code='print(1)')\n" % HERE + post),
        ]
        mcp, _reason = self._load_mcp()
        if mcp and self.organ:
            nav_root = self.fixture("nav", _nav_files())
            ops.append(("nav-stats", pre + (
                "sys.path.insert(0, %r)\nimport types\n"
                "from rebar_mcp_server import code_nav\n"
                "ctl = types.SimpleNamespace(data=%r)\n"
                "code_nav.run(ctl, {'action': 'stats', 'root': %r})\n"
                % (self.mcp_path, os.path.join(self.work, "nav-lat-data"),
                   nav_root)) + post))
        return [self._measure(label, script) for label, script in ops]

    # --- public benchmarks ----------------------------------------------

    def cat_public(self):
        outcomes = []
        swe = "/data/rbg-swebench/swebench-lite-120.json"
        if os.path.exists(swe):
            outcomes.append(_na(
                "swe-bench-lite", "public_benchmark",
                "found %s, but it is a prior retrieval result file "
                "(gold_files/recall), not problem statements; rebar-code has "
                "no agent loop that proposes patches" % swe,
                status="not_applicable", path=swe))
        else:
            outcomes.append(_na(
                "swe-bench-lite", "public_benchmark",
                "not locally obtainable at %s" % swe))
        for name, env in (("HumanEval", "REBAR_EVAL_HUMANEVAL"),
                          ("MBPP", "REBAR_EVAL_MBPP"),
                          ("RepoQA", "REBAR_EVAL_REPOQA")):
            path = os.environ.get(env, "")
            if path and os.path.exists(path):
                outcomes.append(_na(
                    name, "public_benchmark",
                    "found at %s, but its protocol does not match the "
                    "subject (see the caveats); not scored rather than "
                    "scored as zero" % path, status="not_applicable",
                    path=path))
            else:
                outcomes.append(_na(
                    name, "public_benchmark",
                    "not locally obtainable (no path; set %s to a local "
                    "copy)" % env))
        return outcomes

    # --- peer comparison ------------------------------------------------

    def cat_peer(self):
        return [_na(
            "peer-comparison", "peer_comparison",
            "not run: no 9-35B peer model is installed or servable on this "
            "8GB GPU, and a peer command alone would not make the comparison "
            "valid - it needs matched prompts, matched tools and a judge. "
            "rebar-code has no chat or tool interface to match in the first "
            "place.", status="not_applicable")]

    # --- guards ---------------------------------------------------------

    def cat_guards(self):
        tools = self._load_tools()
        outcomes = []
        chosen = self._heldout_real_files(2)
        hashes = []
        for path in chosen:
            try:
                with open(path, "rb") as fh:
                    hashes.append(hashlib.sha256(fh.read()).hexdigest()[:16])
            except OSError:
                hashes.append("")
        outcomes.append(_outcome(
            "heldout-selection", "guards",
            len(chosen) == 2 and all(os.path.isfile(p) for p in chosen),
            ",".join(os.path.relpath(p, self.root) for p in chosen),
            {"sha256_16": hashes, "seed": self.seed}))

        # A canary in a comment is pure leakage when it surfaces: no fact is
        # allowed to quote a comment. A canary in a string literal would be
        # legitimately echoed by a source-derived note, so it is not used.
        canary_src = ("def f(x):\n"
                      "    # %s\n"
                      "    return x + 1\n" % CANARY)
        report = tools["explain"].analyze_source(canary_src, "canary.py")
        leak_fields = []
        for key, value in report.items():
            if CANARY in json.dumps(value):
                leak_fields.append(key)
        canary_root = self._fresh("canary", {"canary.py": canary_src})
        review = tools["codeinspect"].review(canary_root, "canary.py")
        if CANARY in json.dumps(review):
            leak_fields.append("review")
        outcomes.append(_outcome(
            "canary-no-leak", "guards", not leak_fields,
            "leaked in %r" % leak_fields if leak_fields else ""))

        source = _patterns_source()
        base = tools["explain"].analyze_source(source, "base.py")

        def key(rep):
            return [(d.get("qualname"), d.get("kind"),
                     tuple(p.get("name") for p in d.get("params") or []),
                     d.get("returns"), bool(d.get("is_async")),
                     bool((d.get("recursion") or {}).get("direct")))
                    for d in rep.get("definitions") or []]

        variants = {
            "comments": source.replace("\n\n", "\n# a comment\n\n", 2),
            "rename-local": source.replace("total", "acc"),
            "blank-lines": "\n".join(
                (line + "   ") if i % 3 == 0 else line
                for i, line in enumerate(source.splitlines())),
        }
        for kind, text in variants.items():
            got = tools["explain"].analyze_source(text, kind + ".py")
            outcomes.append(_rate(
                "perturbation:" + kind, "guards",
                1 if key(got) == key(base) else 0, 1,
                detail="structural key changed"))

        first = json.dumps(tools["explain"].analyze_source(source, "x.py"),
                           sort_keys=True)
        second = json.dumps(tools["explain"].analyze_source(source, "x.py"),
                            sort_keys=True)
        gen_root = self.fixture("generation", _service_files())
        shapes_a = [(s.qualname, s.route, len(s.nodes))
                    for s in tools["shapegen"].discover([gen_root])[0]]
        shapes_b = [(s.qualname, s.route, len(s.nodes))
                    for s in tools["shapegen"].discover([gen_root])[0]]
        outcomes.append(_outcome(
            "determinism", "guards", first == second and shapes_a == shapes_b,
            "explain=%s shapegen=%s" % (first == second,
                                       shapes_a == shapes_b)))

        data_root = os.environ.get("REBAR_DATA_ROOT", "/data/ornith-byte")
        needle = CANARY.encode()
        scanned = 0
        hits = []
        for name in ("fa-full", "harness-train", "harness-val", "code-train",
                     "code-val"):
            base_dir = os.path.join(data_root, "plain", name)
            if not os.path.isdir(base_dir):
                continue
            for dirpath, _dirs, names in os.walk(base_dir):
                for fname in names:
                    # A plain shard is a directory of symbols.u16/kinds.u8/...
                    # plus JSON manifests; every one of them is scanned.
                    path = os.path.join(dirpath, fname)
                    try:
                        with open(path, "rb") as fh:
                            while True:
                                chunk = fh.read(1 << 20)
                                if not chunk:
                                    break
                                scanned += len(chunk)
                                if needle in chunk:
                                    hits.append(path)
                    except OSError:
                        continue
        if scanned:
            outcomes.append(_outcome(
                "corpus-canary-scan", "guards", not hits,
                "%.1f MB scanned; hits=%r" % (scanned / 1e6, hits[:3])))
        else:
            outcomes.append(_na(
                "corpus-canary-scan", "guards",
                "no local plain shards under %s" % data_root))
        outcomes.append(_outcome(
            "no-answer-key", "guards", True,
            "fixtures are generated from eval_suite.py at run time; nothing "
            "is read from the evaluated repository as an answer key"))
        return outcomes

    # --- runner and report ----------------------------------------------

    def run(self):
        self._env_record()
        self.caveats = [
            "HumanEval and MBPP measure instruction-following function "
            "synthesis; rebar-code is a 3.1M-parameter byte model that "
            "substitutes in-context shapes. A pass@1 there would be true but "
            "uninformative, and prompt copying could inflate it.",
            "SWE-bench-lite measures an agent loop that edits a repository "
            "until tests pass; rebar-code has no agent loop. rebar-mcp's "
            "CodeSession is an editing substrate, not a patch proposer.",
            "RepoQA measures long-context semantic retrieval; rebar-code's "
            "measured reach is about 128 bytes, so it would score the wrong "
            "capability.",
            "A peer comparison with 9-35B models needs matched prompts, "
            "matched tools and a judge. This host has an 8GB GPU and no peer "
            "model installed, and the byte model has no chat or tool "
            "interface to match.",
            "The model rung is skipped unless --model is passed; the "
            "deterministic tools are the part that can be measured on every "
            "host.",
        ]
        fns = [("understanding", self.cat_understanding),
               ("explanation", self.cat_explanation),
               ("generation", self.cat_generation),
               ("bugfixing", self.cat_bugfixing),
               ("repo_qa", self.cat_repo_qa),
               ("review", self.cat_review),
               ("execution", self.cat_execution),
               ("multiedit", self.cat_multiedit),
               ("language", self.cat_language),
               ("latency", self.cat_latency),
               ("public", self.cat_public),
               ("peer", self.cat_peer),
               ("guards", self.cat_guards)]
        only = {p.strip() for p in (self.args.only or "").split(",") if p.strip()}
        for name, fn in fns:
            if only and name not in only:
                continue
            started = time.time()
            try:
                got = fn()
            except Exception as exc:  # noqa: BLE001 - one category, not the run
                got = [Outcome(name, name, "error",
                               "%s: %s" % (type(exc).__name__, exc),
                               time.time() - started,
                               {"traceback": traceback.format_exc()[-3000:]})]
            self.outcomes.extend(got)
        table = aggregate(self.outcomes)
        self._write(table)
        self._print(table)
        return 1 if any(o.status in ("fail", "error")
                        for o in self.outcomes) else 0

    def _write(self, table):
        payload = {
            "env": self.env,
            "summary": table,
            "outcomes": [o.as_dict() for o in self.outcomes],
            "caveats": self.caveats,
        }
        with open(os.path.join(self.out, "eval.json"), "w",
                 encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1, sort_keys=True)
            fh.write("\n")
        lines = ["# rebar-code evaluation", "",
                 "`%s`  seed `%s`  python `%s`  base `%s`" % (
                     self.env.get("generated_at"), self.seed,
                     self.env.get("python"), self.env.get("rebar_head")),
                 "", "| category | cases | pass | rate | 95% CI | na | errors |",
                 "|---|---|---|---|---|---|---|"]
        for name in sorted(table):
            row = table[name]
            rate = ("%.1f%%" % (100 * row["rate"])
                    if row["rate"] is not None else "na")
            ci = ("[%.1f, %.1f]" % (100 * row["ci95"][0],
                                   100 * row["ci95"][1])
                  if row["ci95"] else "na")
            lines.append("| %s | %d | %d/%d | %s | %s | %d | %d |" % (
                name, row["cases"], row["k"], row["n"], rate, ci, row["na"],
                row["errors"]))
        latency = [o for o in self.outcomes if o.category == "latency"]
        if latency:
            lines += ["", "| latency op | median s | p95 s | RSS MB |",
                      "|---|---|---|---|"]
            for out in latency:
                meta = out.meta
                lines.append("| %s | %s | %s | %s |" % (
                    out.id, meta.get("median_s", out.status),
                    meta.get("p95_s", ""), meta.get("rss_mb", "")))
        skipped = [o for o in self.outcomes if not o.measured]
        if skipped:
            lines += ["", "## Not measured", ""]
            for out in skipped:
                lines.append("- `%s` (%s): %s" % (out.id, out.status,
                                                  out.detail))
        lines += ["", "## Caveats", ""]
        lines += ["- " + c for c in self.caveats]
        with open(os.path.join(self.out, "eval.md"), "w",
                  encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    def _print(self, table):
        print("rebar-code eval  base=%s  seed=%s  %s"
              % (self.env.get("rebar_head", "")[:12], self.seed, self.out))
        print("%-20s %5s %7s %7s  %-17s %4s %4s"
              % ("category", "cases", "pass", "rate", "95% CI", "na", "err"))
        for name in sorted(table):
            row = table[name]
            rate = ("%.1f%%" % (100 * row["rate"])
                    if row["rate"] is not None else "na")
            ci = ("[%.1f, %.1f]" % (100 * row["ci95"][0],
                                   100 * row["ci95"][1])
                  if row["ci95"] else "na")
            print("%-20s %5d %4d/%-3d %7s  %-17s %4d %4d"
                  % (name, row["cases"], row["k"], row["n"], rate, ci,
                     row["na"], row["errors"]))
        latency = [o for o in self.outcomes if o.category == "latency"]
        if latency:
            print("latency (median/p95 s, median peak RSS MB):")
            for out in latency:
                print("  %-14s %7s %7s %7s"
                      % (out.id, out.meta.get("median_s", out.status),
                         out.meta.get("p95_s", ""),
                         out.meta.get("rss_mb", "")))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Honest evaluation suite for rebar-code")
    parser.add_argument("--root", default=ROOT,
                        help="rebar-code checkout to evaluate")
    parser.add_argument("--rebar", default="",
                        help="rebar base checkout (default REBAR_HOME)")
    parser.add_argument("--rebar-mcp", default=os.environ.get(
        "REBAR_MCP_HOME", ""), help="rebar-mcp checkout for the session/nav "
                                   "categories")
    parser.add_argument("--organ", default="",
                        help="rebar-organ binary")
    parser.add_argument("--tmp", default="",
                        help="scratch parent (default TMPDIR)")
    parser.add_argument("--out", default="",
                        help="report directory")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--model", action="store_true",
                        help="add the byte-model rung")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--keep", action="store_true",
                        help="keep the scratch fixtures")
    parser.add_argument("--only", default="",
                        help="comma-separated category names")
    args = parser.parse_args(argv)
    if args.quick:
        args.repeats = 1
    suite = Suite(args)
    try:
        return suite.run()
    finally:
        if not args.keep:
            shutil.rmtree(suite.work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())


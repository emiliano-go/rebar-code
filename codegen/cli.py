"""The code tools as a command line, for terminals, hooks and CI.

The MCP server is the harness surface; this is the same seven tools reached
from a shell, so a git hook, a CI job or an editor task can use them without
an MCP client:

    python3 codegen/cli.py status
    python3 codegen/cli.py review path/to/file.py
    python3 codegen/cli.py review --staged
    python3 codegen/cli.py outline path/to/file.py --json
    python3 codegen/cli.py explain path/to/file.py --symbol Cls.method
    python3 codegen/cli.py generate path/to/tree --limit 5
    python3 codegen/cli.py run --code 'print(1)'

Exit codes are the contract a hook or CI reads:

    0   the tool ran and nothing gated
    1   review found something (``run`` propagates the sandboxed command's
        own exit code instead)
    2   usage error, bad argument, or the tool raised
    3   the tool could not run here (no base checkout, no target, no model)

``--json`` prints the same structured payload the MCP reply carries.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_USAGE = 2
EXIT_NA = 3


# --- the tools ---------------------------------------------------------------

def call(name, arguments):
    """One tool, through the same handler the MCP server dispatches to."""
    try:
        payload = server.HANDLERS[name](arguments)
    except Exception as exc:  # a tool error is a message, not a traceback
        sys.stderr.write("rc: %s failed: %s: %s\n"
                         % (name, type(exc).__name__, exc))
        return None
    payload["presentation"] = server.presentation(payload)
    return payload


def emit(payload, args, renderer):
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, default=str))
    elif not getattr(args, "quiet", False):
        print(renderer(payload))


def review_exit(payload, strict=False):
    """A review gates on what it found, then on whether anything ran."""
    if payload.get("total_findings"):
        return EXIT_FINDINGS
    if payload.get("status") != "done":
        return EXIT_NA
    if strict and payload.get("engines_na"):
        return EXIT_NA
    return EXIT_OK


def cmd_status(args):
    payload = call("code_status", {})
    if payload is None:
        return EXIT_USAGE
    emit(payload, args, server.text_status)
    return EXIT_OK if payload.get("ready") else EXIT_NA


def cmd_review(args):
    if (args.staged or args.staged_diff or args.changed is not None
            or args.diff is not None):
        return review_git(args)
    if not args.target:
        sys.stderr.write("rc: review needs a TARGET or --staged/--staged-diff/"
                         "--changed/--diff\n")
        return EXIT_USAGE
    payload = call("code_review", {"target": args.target, "mode": args.mode})
    if payload is None:
        return EXIT_USAGE
    emit(payload, args, server.text_review)
    return review_exit(payload, args.strict)


def cmd_outline(args):
    payload = call("code_outline", {"target": args.target})
    if payload is None:
        return EXIT_USAGE
    emit(payload, args, server.text_outline)
    return EXIT_OK if payload.get("status") == "done" else EXIT_NA


def cmd_explain(args):
    payload = call("code_explain", {"target": args.target,
                                   "symbol": args.symbol or "",
                                   "scope": args.scope or ""})
    if payload is None:
        return EXIT_USAGE
    emit(payload, args, server.text_explain)
    return EXIT_OK if payload.get("status") == "done" else EXIT_NA


def cmd_scaffold(args):
    payload = call("code_scaffold",
                   {"instruction": " ".join(args.instruction),
                    "template_root": args.template_root or ""})
    if payload is None:
        return EXIT_USAGE
    emit(payload, args, server.text_scaffold)
    return EXIT_OK if payload.get("status") == "done" else EXIT_NA


def cmd_generate(args):
    payload = call("code_generate", {
        "target": args.target or "",
        "limit": args.limit,
        "use_model": args.model,
        "ckpt": args.ckpt or "",
        "gate_ckpt": args.gate_ckpt or "",
        "index": args.index or "",
        "dev": args.dev,
    })
    if payload is None:
        return EXIT_USAGE
    emit(payload, args, server.text_generate)
    if payload.get("status") != "done":
        return EXIT_NA
    if args.require_model and (payload.get("model") or {}).get("status") != "done":
        return EXIT_NA
    return EXIT_OK


def cmd_run(args):
    code = args.code
    if args.file:
        try:
            with open(args.file, "r", encoding="utf-8", errors="replace") as fh:
                code = fh.read()
        except OSError as exc:
            sys.stderr.write("rc: cannot read %s: %s\n" % (args.file, exc))
            return EXIT_USAGE
    if code is None and args.command is None:
        code = sys.stdin.read()

    files = {}
    for spec in args.add or []:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            sys.stderr.write("rc: --add wants RELPATH=FILE, got %r\n" % spec)
            return EXIT_USAGE
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                files[name] = fh.read()
        except OSError as exc:
            sys.stderr.write("rc: cannot read %s: %s\n" % (path, exc))
            return EXIT_USAGE

    command = None
    if args.command is not None:
        command = (args.command if args.shell
                   else shlex.split(args.command))

    env = {}
    for spec in args.env or []:
        key, sep, value = spec.partition("=")
        if not sep or not key:
            sys.stderr.write("rc: --env wants KEY=VALUE, got %r\n" % spec)
            return EXIT_USAGE
        env[key] = value

    arguments = {
        "code": code or "",
        "language": args.language,
        "command": command,
        "files": files,
        "stdin": args.stdin,
        "network": args.network,
        "shell": args.shell,
        "env": env,
        "keep_workspace": args.keep_workspace,
    }
    for flag, key in (("timeout", "timeout_s"), ("memory_mb", "memory_mb"),
                      ("output_kb", "output_kb"), ("disk_mb", "disk_mb")):
        value = getattr(args, flag)
        if value is not None:
            arguments[key] = value

    payload = call("code_run", arguments)
    if payload is None:
        return EXIT_USAGE
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        sys.stdout.write(payload.get("stdout") or "")
        sys.stdout.flush()
        sys.stderr.write(payload.get("stderr") or "")
        if payload.get("stdout_truncated") or payload.get("stderr_truncated"):
            sys.stderr.write("rc: output truncated by the sandbox\n")
    code = payload.get("exit_code")
    if code is None:
        if not payload.get("stderr"):
            sys.stderr.write("rc: run %s %s\n" % (
                payload.get("status"),
                payload.get("reason") or payload.get("detail") or ""))
        return EXIT_USAGE
    return max(0, min(125, int(code)))


# --- git-driven review -------------------------------------------------------

def git(*argv):
    """Run git in the review root; None on failure, with its stderr shown."""
    done = subprocess.run(["git", "-C", review_root] + list(argv),
                          capture_output=True, text=True)
    if done.returncode != 0:
        sys.stderr.write("rc: git %s failed: %s\n"
                         % (" ".join(argv), done.stderr.strip()))
        return None
    return done


def git_files(*argv):
    done = git(*argv)
    if done is None:
        return None
    return [name for name in done.stdout.split("\0") if name]


def has_head():
    done = subprocess.run(["git", "-C", review_root, "rev-parse", "--verify",
                           "--quiet", "HEAD"], capture_output=True, text=True)
    return done.returncode == 0


def review_git(args):
    """Review what a hook or CI actually cares about: the pending change."""
    if args.diff is not None or args.staged_diff:
        if args.staged_diff:
            diff = git("diff", "--cached")
        elif args.diff in (None, "HEAD") and not has_head():
            # A repository's first commit has no HEAD to diff against; the
            # index is the pending change in that case.
            diff = git("diff", "--cached")
        else:
            diff = git("diff", args.diff or "HEAD")
        if diff is None:
            return EXIT_USAGE
        if not diff.stdout.strip():
            if not args.quiet:
                print("rc: no pending diff")
            return EXIT_OK
        return review_diff(diff.stdout, args)

    if args.staged:
        names = git_files("diff", "--cached", "--name-only",
                          "--diff-filter=ACMR", "-z")
    elif args.changed in (None, "HEAD") and not has_head():
        names = git_files("diff", "--cached", "--name-only", "-z")
        untracked = git_files("ls-files", "--others", "--exclude-standard", "-z")
        if names is not None and untracked is not None:
            names += untracked
    else:
        rev = args.changed or "HEAD"
        names = git_files("diff", "--name-only", "--diff-filter=ACMR",
                          rev, "-z")
        untracked = git_files("ls-files", "--others", "--exclude-standard", "-z")
        if names is not None and untracked is not None:
            names += untracked
    if names is None:
        return EXIT_USAGE
    existing = [name for name in names
                if os.path.isfile(os.path.join(review_root, name))]
    return review_many(existing, args)


def review_diff(diff_text, args):
    """Review a unified diff: the base engine reads only its added lines."""
    fd, path = tempfile.mkstemp(prefix="rebar-review-", suffix=".diff")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(diff_text)
        payload = call("code_review", {"target": path, "mode": args.mode})
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    if payload is None:
        return EXIT_USAGE
    emit(payload, args, server.text_review)
    return review_exit(payload, args.strict)


def review_many(paths, args):
    """Review one file at a time and report the union of their findings."""
    if not paths:
        if not args.quiet:
            print("rc: no files to review")
        return EXIT_OK
    shown = paths[:args.max_files]
    if len(paths) > len(shown) and not args.quiet:
        sys.stderr.write("rc: %d files, reviewing the first %d (--max-files)\n"
                         % (len(paths), len(shown)))
    payloads, unavailable = [], []
    for name in shown:
        payload = call("code_review", {"target": name, "mode": args.mode})
        if payload is None:
            unavailable.append(name)
            continue
        payloads.append(payload)
        if payload.get("status") != "done":
            unavailable.append("%s (%s)" % (name, payload.get("reason") or
                                            payload.get("status")))

    findings, seen = [], set()
    for payload in payloads:
        for finding in payload.get("findings") or []:
            key = (finding.get("engine"), finding.get("file"),
                   finding.get("line"), finding.get("code"),
                   finding.get("message"))
            if key in seen:  # the engines can report one defect twice
                continue
            seen.add(key)
            findings.append(finding)
    counts = {}
    for finding in findings:
        engine = finding.get("engine") or "unknown"
        counts[engine] = counts.get(engine, 0) + 1
    engines_na = sorted({engine for payload in payloads
                         for engine in payload.get("engines_na") or []})
    combined = {
        "status": "done" if payloads else "na",
        "mode": args.mode,
        "files": payloads,
        "total_findings": len(findings),
        "findings": findings,
        "counts": counts,
        "engines_na": engines_na,
        "unavailable": unavailable,
        "clean": not findings,
    }
    if args.json:
        print(json.dumps(combined, indent=2, default=str))
    elif not args.quiet:
        for finding in findings:
            print("%s:%s [%s/%s] %s" % (
                finding.get("file") or "?",
                finding.get("line") or 0,
                finding.get("engine") or "?",
                finding.get("code") or "-",
                finding.get("message") or ""))
        print("%d finding%s in %d file%s%s" % (
            len(findings), "" if len(findings) == 1 else "s",
            len(payloads), "" if len(payloads) == 1 else "s",
            "" if not engines_na else
            " (engines na: %s)" % ", ".join(engines_na)))
    return review_exit(combined, args.strict)


# --- argument parsing --------------------------------------------------------

review_root = os.getcwd()


def default_root():
    """The repository the user is in, so relative targets mean what they look like."""
    try:
        done = subprocess.run(["git", "rev-parse", "--show-toplevel"],
                              capture_output=True, text=True, timeout=5)
        if done.returncode == 0 and done.stdout.strip():
            return done.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return os.getcwd()


def common_flags():
    """Flags accepted before or after the subcommand."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--json", action="store_true",
                        default=argparse.SUPPRESS,
                        help="print the structured payload")
    parser.add_argument("--quiet", action="store_true",
                        default=argparse.SUPPRESS,
                        help="print nothing; the exit code is the answer")
    parser.add_argument("--root", default=argparse.SUPPRESS,
                        help="repository the targets resolve under "
                             "(default: the git top level)")
    parser.add_argument("--base", default=argparse.SUPPRESS,
                        help="REBAR_HOME for this call")
    return parser


def build_parser():
    common = common_flags()
    parser = argparse.ArgumentParser(
        prog="rc", description=__doc__.split("\n")[0],
        parents=[common])
    sub = parser.add_subparsers(dest="subcommand", metavar="COMMAND")

    p = sub.add_parser("status", parents=[common],
                       help="what is installed, and is it ready")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("review", parents=[common],
                       help="lint or security review")
    p.add_argument("target", nargs="?",
                   help="file or directory, relative to --root")
    p.add_argument("--mode", choices=("lint", "security"), default="lint")
    p.add_argument("--staged", action="store_true",
                   help="review the files staged in the index")
    p.add_argument("--staged-diff", action="store_true",
                   help="review the staged diff (added lines only)")
    p.add_argument("--changed", nargs="?", const="HEAD", default=None,
                   metavar="REV",
                   help="review files changed against REV (default HEAD)")
    p.add_argument("--diff", nargs="?", const="HEAD", default=None,
                   metavar="REV",
                   help="review the uncommitted diff against REV")
    p.add_argument("--max-files", type=int, default=200)
    p.add_argument("--strict", action="store_true",
                   help="exit 3 when an engine could not run")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("outline", parents=[common],
                       help="a module's structure from the AST")
    p.add_argument("target")
    p.set_defaults(func=cmd_outline)

    p = sub.add_parser("explain", parents=[common],
                       help="parsed facts about a file and one symbol")
    p.add_argument("target")
    p.add_argument("--symbol", default="")
    p.add_argument("--scope", default="")
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser("scaffold", parents=[common],
                       help="stamp a template tree with a rename map")
    p.add_argument("instruction", nargs="+")
    p.add_argument("--template-root", default="")
    p.set_defaults(func=cmd_scaffold)

    p = sub.add_parser("generate", parents=[common],
                       help="discover shapes and derive their slots")
    p.add_argument("target", nargs="?", default="")
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("--model", action="store_true",
                   help="fill with the byte model when it is available")
    p.add_argument("--require-model", action="store_true",
                   help="exit 3 when the model cannot fill")
    p.add_argument("--ckpt", default="")
    p.add_argument("--gate-ckpt", default="")
    p.add_argument("--index", default="")
    p.add_argument("--dev", default="cpu")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("run", parents=[common],
                       help="run code in the bounded sandbox")
    p.add_argument("--code")
    p.add_argument("--file", help="read the snippet from this file")
    p.add_argument("--command", help="argv string, or a shell line with --shell")
    p.add_argument("--language", default="python")
    p.add_argument("--stdin")
    p.add_argument("--add", action="append", metavar="RELPATH=FILE",
                   help="put a file in the sandbox workspace (repeatable)")
    p.add_argument("--env", action="append", metavar="KEY=VALUE")
    p.add_argument("--timeout", type=float)
    p.add_argument("--memory-mb", type=int)
    p.add_argument("--output-kb", type=int)
    p.add_argument("--disk-mb", type=int)
    p.add_argument("--network", action="store_true")
    p.add_argument("--shell", action="store_true")
    p.add_argument("--keep-workspace", action="store_true")
    p.set_defaults(func=cmd_run)
    return parser


def main(argv=None):
    global review_root
    parser = build_parser()
    args = parser.parse_args(argv)
    # A flag may be given before or after the subcommand; SUPPRESS keeps the
    # later parser from overwriting it, so fill only what nobody set.
    for key, value in (("json", False), ("quiet", False),
                       ("root", None), ("base", None)):
        if not hasattr(args, key):
            setattr(args, key, value)
    if not getattr(args, "subcommand", None):
        parser.print_help(sys.stderr)
        return EXIT_USAGE
    review_root = os.path.abspath(args.root or default_root())
    os.environ.setdefault("REBAR_VERIFY_PYTHON", sys.executable)
    if args.base:
        os.environ["REBAR_HOME"] = os.path.abspath(args.base)
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(ROOT, "model"))
    global server
    import server  # noqa: E402  (after REBAR_HOME is set)
    server.ROOT = review_root
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

"""Local checkout roots for the codegen corpus builders.

Both roots are machine-local; the environment overrides them so a run on
another machine needs no edit, and the historical checkout stays the
default.
"""
import os

APP = os.environ.get(
    "REBAR_CODEGEN_APP",
    "/home/eclipse/Documents/GitHub/ego-backdoor")
HARNESS = os.environ.get(
    "REBAR_CODEGEN_HARNESS",
    "/home/eclipse/Documents/GitHub/harness")
VENV_SITE = os.path.join(APP, "venv", "lib",
                        "python3.12", "site-packages")

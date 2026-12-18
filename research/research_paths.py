"""Local app checkout used by the probe builders.

Machine-local, so the environment overrides it; the historical checkout is
the default.
"""
import os

APP = os.environ.get(
    "REBAR_CODEGEN_APP",
    "/home/eclipse/Documents/GitHub/ego-backdoor")
MAIN = os.path.join(APP, "main.py")

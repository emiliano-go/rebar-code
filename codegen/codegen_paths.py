"""Local checkout roots for the codegen experiments.

The app and its virtualenv are machine-local, so they are read from the
environment with the historical checkout as the default: moving the
experiment to another machine is a variable, not a code edit.
"""
import os

APP = os.environ.get(
    "REBAR_CODEGEN_APP",
    "/home/eclipse/Documents/GitHub/ego-backdoor")
VENV_SITE = os.path.join(APP, "venv", "lib",
                        "python3.12", "site-packages")

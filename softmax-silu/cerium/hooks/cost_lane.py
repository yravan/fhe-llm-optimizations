"""Install the DSL variants of hooks/cost/variants.py.

COST_VARIANTS (from the variant's .env) is a '+'-separated list of names in cost/variants.py, e.g. "A3_d3+F1+N2".
Each replaces different functions and keeps their output scale and level (checked by Cerium while it builds).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "cost"))
import variants  # noqa: E402


def install(llama_cerium):
    for name in os.environ["COST_VARIANTS"].split("+"):
        print(f"cost_lane: installing {name}", flush=True)
        variants.install(llama_cerium, name)

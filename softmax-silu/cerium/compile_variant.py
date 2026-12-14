"""Generate the 1-GPU, 1-block Cerium Llama program for one variant.

Same as experiments/compile_llama.py in cerium/team-base.patch (a track hook from experiments/*.py), plus an
optional local hook file: a Python file with install(llama_cerium) that replaces DSL functions on the
module (e.g. silu_internal). FFN width comes from LLAMA_FFN_DIM (patches/ffn-dim.patch).
Run from the variant directory, with the team checkout on PYTHONPATH:
  python compile_variant.py --track baseline [--hook hooks/bilinear_glu.py] --output outputs
"""
import argparse
import importlib.util
import os
from pathlib import Path
import sys

from experiments.compile_llama import HOOKS, install

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--track", choices=HOOKS, default="baseline")
parser.add_argument("--hook", type=Path, action="append", default=[],
                    help="local hook file with install(llama_cerium); repeat to stack hooks (installed in order)")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--function", help="compile only this function (the whole program is still built, so every\n"
                    "level and scale is checked); for quick checks of a hook off the cluster")
opts = parser.parse_args()

import experiments
sys.path.insert(0, str(Path(experiments.__file__).resolve().parents[1] / "benchmarks/llama"))
import llama_cerium

install(llama_cerium, opts.track)
for n, path in enumerate(opts.hook):
    spec = importlib.util.spec_from_file_location(f"local_hook{n}", path)
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    hook.install(llama_cerium)
os.environ.update(LLAMA_SKIP_GLOBAL_FUNCTIONS="0", LLAMA_SKIP_GPU_LOCAL_FUNCTIONS="0")
opts.output.mkdir(parents=True, exist_ok=True)
llama_cerium.main(1, 1, str(opts.output.resolve()) + "/", only_function=opts.function)

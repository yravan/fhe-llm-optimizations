"""Run a Cerium script (generate_remap_weights.py, llama_runner.py) with a variant's constants at their exact
scales: with_defaults.py, but the inputs a variant adds take their (value, scale) from constants/<variant>.json (written
by scale_solve.py) instead of placeholders. Any added name missing from it still gets a placeholder
and is listed, so a run with one is visibly not a values run.
  python with_constants.py <extra_inputs.json> <constants.json> <script.py> [args...]
"""
import json
import runpy
import sys
from pathlib import Path

extra = json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0, str(Path(__file__).parent))
import constants_json  # noqa: E402

constants = constants_json.load(sys.argv[2])
script = Path(sys.argv[3]).resolve()
sys.argv = [str(script)] + sys.argv[4:]
sys.path.insert(0, str(script.parent))

import cerium.runtime as runtime  # noqa: E402

Original = runtime.RawInputsWrapper
missing = sorted(n for n in extra if n not in constants)
print(f"with_constants: {len(constants)} constants; no value for {missing}", flush=True)


def with_constants(inputs, *args):
    # every wrapper the script builds (as with_defaults.py): the constants dict, the remap's, the samples'
    for name, (value, scale) in constants.items():
        if name.startswith("rp_") or name not in inputs:
            inputs[name] = (value, float(scale))
    for name in missing:
        kind, length = extra[name]
        inputs.setdefault(name, ([1.0] * length if kind == "p" else 1.0, 2.0 ** 28))
    return Original(inputs, *args)


runtime.RawInputsWrapper = with_constants
runpy.run_path(str(script), run_name="__main__")

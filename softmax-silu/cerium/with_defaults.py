"""Run a Cerium script (generate_remap_weights.py, llama_runner.py) with placeholder values for the plaintext
inputs that a variant adds (new scalars, coefficients, scales), so new DSL code runs without new packing code.
  python with_defaults.py <extra_inputs.json> <script.py> [args...]
extra_inputs.json: {name: [kind, length]} (kind s = scalar, p = plaintext vector), written by stage.sh prep as
the variant's compiled inputs minus the baseline's. Every RawInputsWrapper built by the script gets each
missing name as (1.0 or [1.0] * length, 2**28). Timing is data-oblivious; the decrypted values are not
meaningful for a variant that uses placeholders.
"""
import json
import runpy
import sys
from pathlib import Path

extra = json.loads(Path(sys.argv[1]).read_text())
script = Path(sys.argv[2]).resolve()
sys.argv = [str(script)] + sys.argv[3:]
sys.path.insert(0, str(script.parent))

import cerium.runtime as runtime  # noqa: E402

Original = runtime.RawInputsWrapper


def with_placeholders(inputs, *args):
    added = 0
    for name, (kind, length) in extra.items():
        if name not in inputs:
            inputs[name] = ([1.0] * length if kind == "p" else 1.0, 2.0 ** 28)
            added += 1
    if added:
        print(f"with_defaults: {added} placeholder inputs added", flush=True)
    return Original(inputs, *args)


runtime.RawInputsWrapper = with_placeholders
runpy.run_path(str(script), run_name="__main__")

"""Plaintext/scalar/remapable input names of a compiled variant, minus a reference variant's:
  python input_names.py <variant>/outputs/compiled <baseline>/outputs/compiled > extra_inputs.json
Parses each function's program_inputs / remapable_inputs ("id | name:kind[:length] | levels" lines)."""
import json
import sys
from pathlib import Path


def names(compiled):
    found = {}
    for path in list(Path(compiled).glob("*/program_inputs")) + list(Path(compiled).glob("*/remapable_inputs")):
        stream = None
        for line in path.read_text().splitlines():
            if line.endswith("Stream:"):
                stream = line.split()[0]
                continue
            parts = line.split("|")
            if len(parts) < 2 or stream == "Ciphertext":
                continue
            fields = parts[1].strip().split(":")
            kind = "s" if fields[1] == "s" else "p"
            found[fields[0]] = [kind, int(fields[2]) if len(fields) > 2 else 1]
    return found


variant, reference = names(sys.argv[1]), names(sys.argv[2])
print(json.dumps({k: v for k, v in sorted(variant.items()) if k not in reference}, indent=1))

"""Cerium's real bootstrap error, from a REPACK_STAGE_DUMP run: each 1/x bootstrap's input and output were
decrypted (test outputs block<b>_dbg_H<i>, label P15 P14 / 2^6, stage names = hooks DUMPS order).
  python dump_diag.py <fhe_outputs/sample0_block0.pkl> <constants.json> <stages.json> <out.json>
For each site: input pair [y0, y1] (y1 real before the [1, i] factor, imaginary for rp_G), output z = factor x
[Re, Im] of y0 + i y1. Error = z / factor - y in message units, its max and rms, and both relative to max |y|."""
import json
import pickle
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
import constants_json  # noqa: E402
from primes import Primes as P  # noqa: E402  (benchmarks/llama on PYTHONPATH or copied)

enc = pickle.load(open(sys.argv[1], "rb"))
consts = constants_json.load(sys.argv[2])
stages = json.load(open(sys.argv[3]))
label = P[15] * P[14] / (1 << 6)


def get(idx):
    return np.asarray(enc[f"block{1 + idx // 16}_dbg_H{idx % 16}"], complex) * label


rep = {}
for j in range(0, len(stages), 2):
    name = stages[j].replace(" in", "")
    yin = [get(2 * j), get(2 * j + 1)]
    zout = [get(2 * j + 2), get(2 * j + 3)]
    d = consts[f"{name}_sf"][1]
    x = yin[0] + (yin[1] if name == "rp_G" else 1j * yin[1].real)    # what the bootstrap takes
    want = [x.real, x.imag]
    err = np.concatenate([(zout[p].real / d - want[p]) for p in range(2)])
    mx = max(np.abs(want[0]).max(), np.abs(want[1]).max())
    rep[name] = {"factor": d, "max_message": float(mx), "log2_max_err": float(np.log2(np.abs(err).max())),
                 "log2_rms_err": float(np.log2(np.sqrt((err ** 2).mean()))),
                 "max_err_over_max_message": float(np.abs(err).max() / mx)}
    print(name, rep[name])
json.dump(rep, open(sys.argv[4], "w"), indent=1)

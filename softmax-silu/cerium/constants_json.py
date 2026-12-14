"""constants/<variant>.json: {name: [value, scale]} for the inputs a variant adds. A complex number is
{"re", "im"}; a slot vector is {"slots": n, "at": {slot: value}} (zero elsewhere)."""
import json

import numpy as np


def _enc(x):
    if isinstance(x, np.ndarray):
        return {"slots": x.size, "at": {str(i): _enc(x[i].item()) for i in np.flatnonzero(x)}}
    if isinstance(x, (list, tuple)):
        return [_enc(v) for v in x]
    if isinstance(x, complex):
        return {"re": x.real, "im": x.imag}
    return x.item() if isinstance(x, np.generic) else x


def _dec(x):
    if isinstance(x, list):
        return [_dec(v) for v in x]
    if isinstance(x, dict) and "slots" in x:
        vals = {int(i): _dec(v) for i, v in x["at"].items()}
        a = np.zeros(x["slots"], complex if any(isinstance(v, complex) for v in vals.values()) else float)
        for i, v in vals.items():
            a[i] = v
        return a
    if isinstance(x, dict):
        return complex(x["re"], x["im"])
    return x


def save(consts, path):
    with open(path, "w") as f:
        json.dump({k: _enc(list(v)) for k, v in consts.items()}, f, indent=1)


def load(path):
    with open(path) as f:
        return {k: tuple(_dec(v)) for k, v in json.load(f).items()}

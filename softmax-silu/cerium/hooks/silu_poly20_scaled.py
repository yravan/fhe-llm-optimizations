"""Sign-free SiLU of degree 20 on [-16, 16], no clamp (harness F3R16d20; cost-lane F2_d20, variants.silu_like kind
poly), written so that it decrypts correctly, as silu_f3soft_scaled.py: every constant its own name (rs_*), and the
pair is made [x0, i x1] before its second bootstrap. silu(v, w) = q(v / 16) w, q a degree-20 power-basis fit of
SiLU(16 u) on [-1, 1] (Chebyshev least squares, converted): the trained per-layer 1B coefficients do not apply to
the 8B. The 1/16 costs no op: the first bootstrap's factor is encoded as value 1/16 (SF_VALUES), so the message is
unchanged and its value is read 16x smaller; in v's own units the power-basis coefficients (a_i / 16^i) would be
too small to encode. constant_values() gives each value; scale_solve.py silu (SILU_HOOK) solves the scales.
"""
import numpy as np

DEGREE = 20
RANGE = 16.0


def _fit():
    u = np.cos(np.pi * (np.arange(4000) + 0.5) / 4000)
    g = RANGE * u
    cheb = np.polynomial.chebyshev.chebfit(u, g / (1 + np.exp(-g)), DEGREE)
    return [float(c) for c in np.polynomial.chebyshev.cheb2poly(cheb)]


POLY = _fit()
SF_VALUES = {"rs_bs0_sf": 1 / RANGE}
_names = []


def act(g):
    return np.polynomial.polynomial.polyval(np.asarray(g) / RANGE, POLY)


def constant_names():
    return list(_names)


def constant_values():
    v = {}
    for n in _names:
        if n.startswith("rs_poly_c"):
            v[n] = POLY[int(n.split("_c")[1].split("_")[0])]
        elif n.startswith("rs_j"):
            v[n] = [1.0] if n.endswith("_re") else [1j]
        elif n.endswith("_sf"):
            v[n] = SF_VALUES.get(n, 1.0)
    return v


def install(LC):
    S = LC.SCALE

    def scalar(name, scale, level):
        if name not in _names:
            _names.append(name)
        return LC.getPlaintextInput(name, scale, level, scalar=True)

    def vec(name, scale, level):
        for part in ("_re", "_im"):
            if name + part not in _names:
                _names.append(name + part)
        return LC.MakePeriodicVectorRealImaginary(name, scale, level, 1)

    def down_to(x, level):
        while x.level() > level:
            x = x.modswitch()
        return x

    def align(a, b):
        lvl = min(a.level(), b.level())
        return down_to(a, lvl), down_to(b, lvl)

    def mul(a, b):
        a, b = align(a, b)
        return (a * b).relinearize().doubleRescale()

    count = [0]

    def refresh(x, need, real_pair):
        if x.level() - need >= 2:
            return x
        k = count[0]
        count[0] += 1
        if real_pair:
            x = x * vec(f"rs_j{k}", 0, x.level())
        x = LC.bootstrap(x, "b35_2", 14)
        return x * scalar(f"rs_bs{k}_sf", 0, x.level())

    def poly_levels(d):
        return 2 * ((d - 1).bit_length() + 1)

    def poly(x, d, prefix):                      # variants.poly, names rs_<prefix>_c<i>_<level>
        pw = {1: x}
        for i in range(2, d + 1):
            hi = 1 << (i.bit_length() - 1)
            pw[i] = mul(pw[i // 2], pw[i // 2]) if hi == i else mul(pw[hi], pw[i - hi])
        terms = [(pw[i] * scalar(f"rs_{prefix}_c{i}_{pw[i].level()}", 2 * S, pw[i].level())).doubleRescale()
                 for i in range(1, d + 1)]
        lvl = min(t.level() for t in terms)
        acc = None
        for t in terms:
            t = down_to(t, lvl)
            acc = t if acc is None else acc + t
        return acc + scalar(f"rs_{prefix}_c0_{lvl}", acc.scale(), lvl)

    def build():
        count[0] = 0
        function = LC.CeriumFunction("silu", 1, 0)
        with function:
            v = LC.MakeVector([LC.CiphertextArgument("v0", 2 * S, 2), LC.CiphertextArgument("v1", 2 * S, 2)])
            w = LC.MakeVector([LC.CiphertextArgument("w0", 2 * S, 8), LC.CiphertextArgument("w1", 2 * S, 8)])
            u = refresh(v, poly_levels(DEGREE), False)    # the matmul's pair; the factor's value 1/16 makes u = v/16
            a = poly(u, DEGREE, "poly")
            a = refresh(a, 1 + 4, True)
            a, w_ = align(a, w)
            res = (a * w_).relinearize().rescale()
            res = down_to(res, 6)
            res = LC.BreakVector(res)
            LC.FunctionOutput("res0", res[0])
            LC.FunctionOutput("res1", res[1])
        LC.__dict__["__silu__function__"] = function

    LC.silu_function = build

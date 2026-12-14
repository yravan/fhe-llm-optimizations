"""P3A2c20 repacked (hooks/softmax_repack.py), written so that it decrypts correctly.

Same algorithm and the same bootstraps, ct x ct products and rotations as softmax_repack.py (shift 8, soft-cap
degree 4, softmax_1, Goldschmidt 40 once per block on the gathered row sums, scatter). Two kinds of change:
1. Every constant has its own name (rp_*), so scale_solve.py can give each one the exact scale its site needs.
   softmax_repack.py shared names across sites at different actual scales (b35_2_variant_sf at every refresh,
   softmax_recip_one_<level>_<nominal> across Goldschmidt segments), which no single (value, scale) can serve.
2. A b35_2 bootstrap takes a ciphertext pair as x0 + x1 and returns Re and Im, so the pair's second ciphertext
   must carry its values in the imaginary part, as Cerium arranges with its *_im constants. softmax_repack.py
   bootstrapped real pairs (their values added up). Here:
   - x80 and the shift before exp's input bootstrap are [re, im] vectors (rp_80, rp_shift), as Cerium's zeroPt5;
   - softmax_1's +e^-8 on the gathered sums (second ciphertext imaginary after rp_sum_one) is an [re, im] add;
   - every Goldschmidt refresh (and the 1/x refresh) first multiplies by [1, i] at scale 1 (rp_j*, exact:
     i is X^(N/2) in the ring), one extra pt x ct per bootstrapped pair at its lowest level.
   With REPACK_RECIP=newton the 1/x is self-correcting Newton instead (see RECIP below).
   Op-graph difference against the timed softmax_repack.py: 3 scalar ops become plaintext-vector ops and one
   pt x ct per Goldschmidt refresh is added; no bootstrap, ct x ct or rotation changes.
constant_values() gives each rp_* constant's value (calibrated offline: p3a2_twin.py); scale_solve.py repack
solves the scales and writes constants.pkl for with_constants.py.
"""
import math
import os

import numpy as np

# soft-cap c tanh(s/c) as a degree-4 power basis in A = s/80, fitted on |s| <= 23.8 (real layer-0 scores):
#   c = 20 (default): [0, 0.96497, 0, -3.17181, 0] (p3a2_twin.py); c = 12: [0, 0.868493378, 0, -4.750320536, 0]
#   REPACK_CAP selects c (the exact references use c tanh(s / c)); REPACK_SOFTCAP overrides the coefficients
CAP = float(os.environ.get("REPACK_CAP", 20))
SOFTCAP_COEFFS = {20.0: [0.0, 0.96497, 0.0, -3.17181, 0.0], 12.0: [0.0, 0.868493378, 0.0, -4.750320536, 0.0]}.get(CAP)
if os.environ.get("REPACK_SOFTCAP"):
    SOFTCAP_COEFFS = [float(c) for c in os.environ["REPACK_SOFTCAP"].split(",")]
SOFTCAP_DEGREE = len(SOFTCAP_COEFFS) - 1
SHIFT = 8.0
# 1/x of the row sums + e^-8, from the constant start c = 2 / (LO + HI) (variant env knobs):
#   REPACK_RECIP goldschmidt (default, 40 steps): the timed program; cannot survive bootstrap error (cerium-e2e.md)
#   REPACK_RECIP newton: y <- y (2 - x y) from the bootstrapped x at every step (self-correcting), REPACK_ITERS steps
#   REPACK_HI: the public upper bound (default 128 e^12; real layer-0 sums at shift 8 reach 2.9e3)
RECIP = os.environ.get("REPACK_RECIP", "goldschmidt")
ITERS = int(os.environ.get("REPACK_ITERS", 40 if RECIP == "goldschmidt" else 26))
#   REPACK_PLUS_K: softmax with +k in the denominator (default 1: softmax_1); raises the row sums' floor to k e^-8
#   REPACK_LAST_STEP: bootstrap the sums to level 16 and refresh y right before the last Newton step, so that step
#                     heals the last bootstrap's error (no refresh between 1/x and the scatter)
PLUS_K = float(os.environ.get("REPACK_PLUS_K", 1.0))
LAST_STEP = bool(os.environ.get("REPACK_LAST_STEP"))
LO, HI = PLUS_K * math.exp(-SHIFT), float(os.environ.get("REPACK_HI", 128 * math.exp(12.0)))
STAGE_DUMP = bool(os.environ.get("REPACK_STAGE_DUMP"))   # debug: 1/x's bootstrap inputs and outputs as test outputs
DUMPS = []                                               # their stage names, in output order (block<b>_dbg_H<i>)
CALLS = 8
SLOTS = 32768
RHO = np.exp(0.5j * np.pi / 32)                          # Cerium's exp_vec: (rho (1 + x/128))^32 = i (...)^32

_names = []


def constant_names():
    return list(_names)


def fixed_scales():
    """Constants whose scale is not solved: the [1, i] factors at scale 1 (exact)."""
    return {n: 1.0 for n in _names if n.startswith("rp_j")}


def constant_values():
    slot127 = np.zeros(SLOTS)
    slot127[127::128] = 1.0
    c = 2.0 / (LO + HI)
    v = {"rp_80_re": [80.0], "rp_80_im": [80.0j], "rp_shift_re": [SHIFT], "rp_shift_im": [SHIFT * 1j],
         "rp_exp_oneBy2N_re": [1 / 128], "rp_exp_oneBy2N_im": [RHO / 128], "rp_exp_one_re": [1.0],
         "rp_exp_one_im": [RHO], "rp_sum_one_re": slot127, "rp_sum_one_im": 1j * slot127,
         "rp_plus_one_re": [PLUS_K * math.exp(-SHIFT)], "rp_plus_one_im": [1j * PLUS_K * math.exp(-SHIFT)],
         "rp_keep_re": slot127, "rp_keep_im": slot127, "rp_gs_c": c, "rp_gs_c2": c, "rp_nt_c": c, "rp_nt_c2": c}
    for i, ci in enumerate(SOFTCAP_COEFFS):
        v[f"rp_softcap_c{i}"] = ci
    for n in _names:
        if n.endswith("_sf") or n.startswith("rp_gs_one") or n.startswith("rp_nt_one"):
            v[n] = 1.0
        elif n.startswith("rp_nt_two"):
            v[n] = 2.0
        elif n.startswith("rp_j"):
            v[n] = [1.0] if n.endswith("_re") else [1j]
    return v


def install(LC):
    S = LC.SCALE

    def scalar(name, scale, level, shared=False):
        if name not in _names:
            _names.append(name)
        if shared:
            return LC.getPlaintextInput(name, scale, level, scalar=True)
        return LC.PlaintextInput(name, scale, level, scalar=True)

    def vec(name, scale, level, period=1):
        for part in ("_re", "_im"):
            if name + part not in _names:
                _names.append(name + part)
        return LC.MakePeriodicVectorRealImaginary(name, scale, level, period)

    def down_to(x, level):
        if x.level() < level:
            raise ValueError(f"level {x.level()} below {level}")
        while x.level() > level:
            x = x.modswitch()
        return x

    def mul(a, b):
        lvl = min(a.level(), b.level())
        a, b = down_to(a, lvl), down_to(b, lvl)
        return (a * b).relinearize().doubleRescale()

    count = [0]

    def force_refresh(x):
        return refresh(x, x.level(), True)

    def refresh(x, need, real_pair):
        """softmax_repack.py's V.refresh: bootstrap when fewer than `need` levels above 2 are left. A real pair
        is first made [x0, i x1]; the bootstrap returns both real."""
        if x.level() - need >= 2:
            return x
        k = count[0]
        count[0] += 1
        x_in = x
        if real_pair:
            x = x * vec(f"rp_j{k}", 0, x.level())
        x = LC.bootstrap(x, "b35_2", 14)
        x = x * scalar(f"rp_bs{k}_sf", 0, x.level())
        if STAGE_DUMP:
            dumps.extend([(f"rp_bs{k} in", x_in), (f"rp_bs{k} out", x)])
        return x

    def exp_vec(A, outputDepth):     # llama_cerium.exp_vec with its own constants (another input scale)
        x = (A * vec("rp_exp_oneBy2N", 2 * S, A.level())).doubleRescale()
        x = vec("rp_exp_one", x.scale(), x.level()) + x
        for _ in range(5):
            x = (x * x).relinearize().doubleRescale()
        x = LC.bootstrap(x, "b35_2", outputDepth + 2)
        x = x * scalar("rp_exp_sf", 0, x.level())
        for _ in range(2):
            x = (x * x).relinearize().doubleRescale()
        return x

    def softcap(x):                  # V.poly (power basis), names rp_softcap_c<i>
        pw = {1: x}
        for i in range(2, SOFTCAP_DEGREE + 1):
            hi = 1 << (i.bit_length() - 1)
            pw[i] = mul(pw[i // 2], pw[i // 2]) if hi == i else mul(pw[hi], pw[i - hi])
        terms = [(pw[i] * scalar(f"rp_softcap_c{i}", 2 * S, pw[i].level(), shared=True)).doubleRescale()
                 for i in range(1, SOFTCAP_DEGREE + 1)]
        lvl = min(t.level() for t in terms)
        acc = None
        for t in terms:
            t = down_to(t, lvl)
            acc = t if acc is None else acc + t
        return acc + scalar("rp_softcap_c0", acc.scale(), lvl, shared=True)

    def reciprocal(x, iters):        # V.reciprocal, method goldschmidt (e squared first), unique names
        k = [0]

        def one(like):
            k[0] += 1
            return scalar(f"rp_gs_one{k[0]}", like.scale(), like.level())
        cx = (x * scalar("rp_gs_c", 2 * S, x.level())).doubleRescale()
        e = one(cx) - cx
        y = ((one(e) + e) * scalar("rp_gs_c2", 2 * S, e.level())).doubleRescale()
        if iters > 1:
            e = mul(e, e)
        for i in range(iters - 1):
            if min(y.level(), e.level()) - 2 < 2:
                e, y = refresh(e, 2, True), refresh(y, 2, True)
            y_next = mul(y, one(e) + e)
            if i < iters - 2:
                e = mul(e, e)
            y = y_next
        return y

    def reciprocal_newton(x, iters):   # V.reciprocal, method newton: x bootstrapped once, a fresh copy reused
        k = [0]

        def named(kind, like):
            k[0] += 1
            return scalar(f"rp_nt_{kind}{k[0]}", like.scale(), like.level())
        cx = (x * scalar("rp_nt_c", 2 * S, x.level())).doubleRescale()
        e = named("one", cx) - cx
        y = ((named("one", e) + e) * scalar("rp_nt_c2", 2 * S, e.level())).doubleRescale()   # y1 = c (2 - c x)
        for i in range(iters - 1):
            if y.level() - 4 < 2 or (LAST_STEP and i == iters - 2 and y.level() < x.level()):
                y = refresh(y, 4, True) if y.level() - 4 < 2 else force_refresh(y)
            xy = mul(x, y)
            y = mul(y, named("two", xy) - xy)
        return y

    def stage_to_sum(A0, A1, att_mask_holder):
        A = LC.MakeVector([A0, A1])
        A = LC.bootstrap(A, "b35_2", 14)
        A *= LC.PlaintextInput("QK_bs_scale_factor", 0, A.level(), scalar=True)
        A = softcap(A)
        A = (A * vec("rp_80", 2 * S, A.level())).doubleRescale()       # second ciphertext now imaginary
        A = A - vec("rp_shift", A.scale(), A.level())
        assert A.level() - 12 < 2
        A = LC.bootstrap(A, "b35_2", 14)
        A = A * scalar("rp_A_sf", 0, A.level())
        e = exp_vec(A, 12)
        assert e.level() == 12        # V.refresh(e, 10) and V.down_to(e, 12) of softmax_repack.py: no-ops here
        if att_mask_holder[0] is None:
            att_mask_holder[0] = LC.CiphertextInput("att_mask", 2 * S, e.level())
        e = (e * att_mask_holder[0]).relinearize()
        ssum = e
        e = e.doubleRescale()
        for i in range(7):
            ssum = ssum + (ssum >> 2 ** i)
        ssum = ssum.rescale()
        return e, ssum * vec("rp_sum_one", 2 * S, ssum.level(), 128)

    dumps = []

    def build(suffix=""):
        count[0] = 0
        dumps.clear()
        function = LC.CeriumFunction(f"softmax_128x128_vec{suffix}", 1, 0)
        with function:
            A = [LC.CiphertextArgument(f"A{k}", 2 * S, 2) for k in range(2 * CALLS)]
            holder = [None]
            es, sums = [], []
            for c in range(CALLS):
                e, masked = stage_to_sum(A[2 * c], A[2 * c + 1], holder)
                es.append(e)
                sums.append(masked)
            G = sums[0]
            for c in range(1, CALLS):
                G = G + (sums[c] << c)
            G = G.doubleRescale().rescale()
            G = G + vec("rp_plus_one", G.scale(), G.level())
            G_in = G
            G = LC.bootstrap(G, "b35_2", 14 if LAST_STEP else 12)
            G = G * scalar("rp_G_sf", 0, G.level())
            if STAGE_DUMP:
                dumps.extend([("rp_G in", G_in), ("rp_G out", G)])
            G = LC.MakeVector(LC.BreakVector(G))
            inv = (reciprocal_newton if RECIP == "newton" else reciprocal)(G, ITERS)
            inv = refresh(inv, es[0].level(), True)
            for c in range(CALLS):
                R = inv >> c if c else inv
                R = R * vec("rp_keep", 2 * S, R.level(), 128)
                for i in range(7):
                    R = R + (R << 2 ** i)
                R = R.doubleRescale()
                R = down_to(R, es[c].level())
                s = (es[c] * R).relinearize().rescale()
                s = down_to(s, 9)
                s = LC.BreakVector(s)
                LC.FunctionOutput(f"s{2 * c}", s[0])
                LC.FunctionOutput(f"s{2 * c + 1}", s[1])
            DUMPS.clear()
            for j, (name, t) in enumerate(dumps):
                DUMPS.append(name)
                for p, part in enumerate(LC.BreakVector(t)):
                    LC.FunctionOutput(f"dbg{j}_{p}", part)
        LC.__dict__["__softmax_128x128_vec_function__"] = function

    def attention(x, prefix, block, testOutputPredicate):
        Q, K, Vv = LC.attention_matmul_qkv(x, block)
        QK = [None] * 16
        for i in range(0, 16, 2):
            QK0, QK1 = LC.matmul_ct128x128_ct128x128_transpose((Q[i], Q[i + 1]), K[i // 4], f"attention_{i}")
            QK[i] = QK0.modswitch().modswitch()
            QK[i + 1] = QK1.modswitch().modswitch()
        fn = LC.__dict__["__softmax_128x128_vec_function__"]
        out = LC.CeriumFunctionCall(fn, {f"A{k}": QK[k] for k in range(16)})
        softmax = [out[f"s{k}"] for k in range(16)]
        for j in range(len(DUMPS) if STAGE_DUMP else 0):   # runner labels block<b>_dbg_H<i>: P15 P14 / 2^6
            for p in range(2):
                idx = 2 * j + p
                LC.TestOutput(f"block{1 + idx // 16}_dbg_H{idx % 16}", out[f"dbg{j}_{p}"])
        if os.environ.get("REPACK_TEST_OUTPUTS"):     # debug: decrypt the softmax (runner label attention_softmax<k>)
            for k in range(16):
                LC.TestOutput(f"{prefix}_softmax{k}", softmax[k])
        att = [None] * 16
        for i in range(0, 16, 4):
            att[i:i + 4] = LC.matmul_ct128x128_ct128x128(softmax[i:i + 4], Vv[i // 4], f"attention_{i}")
        return LC.attention_matmul_o(att, block)

    LC.softmax_128x128_vec_function = build
    LC.attention = attention

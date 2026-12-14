"""Candidate approximations written in Cerium's DSL, as replacements of the vendored llama_cerium functions.

Each variant keeps the function's name and its argument/output scales and levels, so the block program
(llama_blocks_1gpu) is unchanged around it:
  softmax_128x128_vec : A0, A1 at (scale 56, level 2) -> s0, s1 at (84, 9)   (AV's input)
  silu                : v at (56, 2), w at (56, 8)    -> res at (84, 6)      (FFN down's input)
  rmsnorm_<t>_1gpu    : X0..15 at (56, 2)             -> res at (84, 13)     (Q/K/V's input)
Bootstraps are placed greedily, the way Cerium's own code does: when the next step needs more levels than
are left, bootstrap (b35_2 = two real cts in one complex bootstrap, 14 levels; b33_2: 19 levels).
Polynomials use the power basis: x^i from a binary power tree, depth ceil(log2 d) ct x ct + 1 for the
coefficients, d - 1 ct x ct and d scalar products, every product followed by a double rescale (Cerium's
28-bit primes: one multiplicative level = 2 DSL levels). Values are placeholders: CKKS cost is
data-oblivious, so only the op graph matters here.

Variant names: <id>[_d<degree>]; see VARIANTS at the bottom.
"""
import functools

from tracetag import TAG


def install(LC, name):
    """name = <id>[_d<degree>][_n<newton iters>][_g<goldschmidt iters>] (option tokens in any order)."""
    base, *tokens = name.split("_")
    opts = {t[0]: int(t[1:]) for t in tokens}
    VARIANTS[base](LC, opts.get("d"), opts)


# ---------------------------------------------------------------- helpers
def down_to(x, level):
    if x.level() < level:
        raise ValueError(f"level {x.level()} below {level}")
    while x.level() > level:
        x = x.modswitch()
    return x


def align(a, b):
    lvl = min(a.level(), b.level())
    return down_to(a, lvl), down_to(b, lvl)


def mul(a, b):
    a, b = align(a, b)
    return (a * b).relinearize().doubleRescale()


def refresh(LC, x, need, cfg="b35_2"):
    """Bootstrap x (Cerium's wrapper: down to level 2, bootstrap, scale fix) if fewer than `need` levels
    above the floor of 2 are left."""
    if x.level() - need >= 2:
        return x
    avail = 14 if cfg.startswith("b35") else 19
    x = LC.bootstrap(x, cfg, avail)
    sf = LC.PlaintextInput(f"{cfg}_variant_sf", 0, x.level(), scalar=True)
    return x * sf


def poly_levels(d):
    return 2 * ((d - 1).bit_length() + 1)       # 2 DSL levels per multiplicative level


def poly(LC, x, d, prefix):
    """p(x) = sum_{i<=d} c_i x^i, power basis. x at scale 56; result at scale 56."""
    S = LC.SCALE
    pw = {1: x}
    for i in range(2, d + 1):
        hi = 1 << (i.bit_length() - 1)
        pw[i] = mul(pw[i // 2], pw[i // 2]) if hi == i else mul(pw[hi], pw[i - hi])
    terms = []
    for i in range(1, d + 1):
        c = LC.getPlaintextInput(f"{prefix}_c{i}_{pw[i].level()}", 2 * S, pw[i].level(), scalar=True)
        terms.append((pw[i] * c).doubleRescale())
    lvl = min(t.level() for t in terms)
    acc = None
    for t in terms:
        t = down_to(t, lvl)
        acc = t if acc is None else acc + t
    c0 = LC.getPlaintextInput(f"{prefix}_c0_{lvl}", acc.scale(), lvl, scalar=True)
    return acc + c0


# ---------------------------------------------------------------- attention (softmax replacements)
def reciprocal(LC, x, iters, method, prefix):
    """1/x on [lo, hi] (public bound) from the constant start c = 2 / (lo + hi): the harness's Newton.
    newton     : y <- y (2 - x y), 2 ct x ct and 2 multiplicative levels per iteration; x is bootstrapped once
                 and a fresh copy is reused, y is bootstrapped when its levels run out
    goldschmidt: the same iterates in product form, e_{k+1} = e_k^2, y_{k+1} = y_k (1 + e_k) (e = 1 - x y):
                 2 ct x ct but 1 multiplicative level per iteration; e and y are both bootstrapped"""
    S = LC.SCALE

    def scalar(name, like):
        return LC.getPlaintextInput(f"{prefix}_{name}_{like.level()}_{like.scale()}", like.scale(), like.level(), scalar=True)

    c = LC.getPlaintextInput(f"{prefix}_c_{x.level()}", 2 * S, x.level(), scalar=True)
    cx = (x * c).doubleRescale()
    e = scalar("one", cx) - cx                     # e0 = 1 - c x
    c2 = LC.getPlaintextInput(f"{prefix}_c2_{e.level()}", 2 * S, e.level(), scalar=True)
    y = ((scalar("one", e) + e) * c2).doubleRescale()   # y1 = c (1 + e0) = c (2 - c x)
    if method != "newton" and iters > 1:
        e = mul(e, e)                              # e1 = e0^2: y_{k+1} = y_k (1 + e_k) uses e_k, k >= 1
    for i in range(iters - 1):
        if method == "newton":
            if y.level() - 4 < 2:
                y = refresh(LC, y, 4)
            xy = mul(x, y)
            y = mul(y, scalar("two", xy) - xy)
        else:
            if min(y.level(), e.level()) - 2 < 2:
                e, y = refresh(LC, e, 2), refresh(LC, y, 2)
            y_next = mul(y, scalar("one", e) + e)
            if i < iters - 2:
                e = mul(e, e)
            y = y_next
    return y


def softmax_like(LC, *, use_max=True, kernel="exp", normalize=True, plus_one=False, degree=None, square=False,
                 softcap=None, recip=None, recip_iters=None):
    """The reference softmax_128x128_vec_function (llama_cerium.py) with its pieces switchable:
    use_max   : subtract the row max (7 rounds of Cerium's sign-based max, 7 bootstraps) or a public shift
    kernel    : exp (Cerium's exp_vec), poly (degree d), relu (Cerium's sign-based max with 0)
    normalize : divide by the row sum (row-sum rotations, bootstrap, inverse via Newton isqrt^2), or not
    plus_one  : softmax_1 (+1 in the denominator)
    square    : square the kernel output (ReLU^2)
    softcap   : logit soft-cap cap * tanh(s / cap) before the shift, tanh as a degree-`softcap` polynomial
    recip     : None = Cerium's 1/sum (6 Newton steps of 1/sqrt, squared); "newton" / "goldschmidt" with
                recip_iters iterations from a constant start (the harness's 1/x; see reciprocal())
    Stages are tagged for the T-scaling: init, max, shift, kernel, mask, sum, inv, final."""
    S = LC.SCALE

    def build(suffix=""):
        function = LC.CeriumFunction(f"softmax_128x128_vec{suffix}", 1, 0)
        with function:
            TAG[0] = "init"
            A0 = LC.CiphertextArgument("A0", 2 * S, 2)
            A1 = LC.CiphertextArgument("A1", 2 * S, 2)
            A = LC.MakeVector([A0, A1])
            A = LC.bootstrap(A, "b35_2", 14)
            A_sf = LC.PlaintextInput("QK_bs_scale_factor", 0, A.level(), scalar=True)
            A *= A_sf
            if softcap:
                TAG[0] = "softcap"
                A = poly(LC, A, softcap, "softcap")
                if use_max:               # the sign-based max needs a fresh ciphertext (it gets one in A0)
                    A = refresh(LC, A, 14)
            if use_max:
                TAG[0] = "max"
                m = LC.array_max_new_vec_short(A)
            TAG[0] = "shift"
            if kernel == "exp":       # the reference's x80 and shift; polys fold both into their coefficients
                forty = LC.PlaintextInput("softmax_80", 2 * S, A.level(), scalar=True)
                A = (A * forty).doubleRescale()
                if use_max:
                    A = A - m
                else:
                    A = A - LC.PlaintextInput("softmax_public_shift", A.scale(), A.level(), scalar=True)
            TAG[0] = "kernel"
            # levels the kernel output must keep: normalized -> 12 (as exp_vec's outputDepth); else mask
            # (1, relin + rescale to 84) above AV's level 9 -> 10
            keep = 12 if normalize else 10
            if kernel == "exp":
                A = refresh(LC, A, 12)        # exp_vec's input needs 1 + 5 squarings (2 DSL levels each)
                e = LC.exp_vec(A, 12)
            elif kernel == "poly":
                A = refresh(LC, A, poly_levels(degree))
                e = poly(LC, A, degree, "attn_poly")
            elif kernel == "relu":
                zero = LC.PlaintextInput("relu_zero", A.scale(), A.level(), scalar=True)
                e = LC.max_new_vec_short(A, zero, 0)
                if square:
                    e = refresh(LC, e, 2 + keep - 2)
                    e = mul(e, e)
            e = refresh(LC, e, keep - 2)
            if normalize:             # the row-sum path below expects e at exp_vec's output level
                e = down_to(e, keep)
            if not normalize:         # sigmoid / ReLU / poly attention: 1/n is folded into the coefficients
                TAG[0] = "mask"
                att_mask = LC.CiphertextInput("att_mask", 2 * S, e.level())
                s = (e * att_mask).relinearize().rescale()
                s = down_to(s, 9)
                s = LC.BreakVector(s)
                TAG[0] = None
                for n in range(2):
                    LC.FunctionOutput(f"s{n}", s[n])
            else:
                normalized_tail(e)
        LC.__dict__["__softmax_128x128_vec_function__"] = function

    def normalized_tail(e):
            TAG[0] = "mask"
            att_mask = LC.CiphertextInput("att_mask", 2 * S, e.level())
            e = (e * att_mask).relinearize()
            ssum = e
            e = e.doubleRescale()
            TAG[0] = "sum"
            for i in range(7):
                ssum = ssum + (ssum >> 2 ** i)
            ssum = ssum.rescale()
            one = LC.MakePeriodicVectorRealImaginary("softmax_one", 2 * S, ssum.level(), 128)
            ssum = ssum * one
            for i in range(7):
                ssum = ssum + (ssum << 2 ** i)
            ssum = ssum.doubleRescale().rescale()
            if plus_one:
                ssum = ssum + LC.PlaintextInput("softmax1_one", ssum.scale(), ssum.level(), scalar=True)
            ssum = LC.bootstrap(ssum, "b35_2", 12)
            sum_sf = LC.PlaintextInput("softmax_sum_sf", 0, ssum.level(), scalar=True)
            ssum = ssum * sum_sf
            ssum = LC.BreakVector(ssum)
            TAG[0] = "inv"
            if recip is None:
                isqrt = LC.MakeVector([LC.inverse_sqrt2(x, 10, "softmax") for x in ssum])
                TAG[0] = "final"
                inv = (isqrt * isqrt).relinearize().doubleRescale()
            else:
                inv = reciprocal(LC, LC.MakeVector(ssum), recip_iters, recip, "softmax_recip")
                inv = refresh(LC, inv, e.level() - 2)
                inv = down_to(inv, e.level())
                TAG[0] = "final"
            s = (e * inv).relinearize().rescale()
            s = down_to(s, 9)
            s = LC.BreakVector(s)
            TAG[0] = None
            for n in range(2):
                LC.FunctionOutput(f"s{n}", s[n])

    return build


def use_softmax(LC, **kw):
    LC.softmax_128x128_vec_function = softmax_like(LC, **kw)


# ---------------------------------------------------------------- FFN activation (SiLU replacements)
def silu_like(LC, *, kind, degree=None, v_level=2, softclamp=3):
    """silu(v, w) -> act(v) * w. kind: bilinear (v * w), poly (degree d), relu2 (Cerium's sign, squared)."""
    S = LC.SCALE

    def build():
        function = LC.CeriumFunction("silu", 1, 0)
        with function:
            v = LC.MakeVector([LC.CiphertextArgument("v0", 2 * S, v_level), LC.CiphertextArgument("v1", 2 * S, v_level)])
            w = LC.MakeVector([LC.CiphertextArgument("w0", 2 * S, 8), LC.CiphertextArgument("w1", 2 * S, 8)])
            if kind == "bilinear":
                a = refresh(LC, v, 1 + 4)
            elif kind == "poly":
                v = refresh(LC, v, poly_levels(degree))
                a = poly(LC, v, degree, "silu_poly")
                a = refresh(LC, a, 1 + 4)     # high degrees run out of levels before the product with w
            elif kind == "clamp_poly":
                # hard clamp to [-R, R] with Cerium's composite sign (2 thresholds, evaluated side by side like
                # Cerium's 3), then the degree-d polynomial: x_c = v + (R - v) step(v - R) + (-R - v) step(-v - R)
                v = refresh(LC, v, 19, cfg="b33_2")
                vRF = LC.PlaintextInput("clamp_vRF", 0, v.level(), scalar=True)
                vr = v * vRF
                steps = []
                for name in ("hi", "lo"):
                    C = LC.PlaintextInput(f"clamp_C_{name}", vr.scale(), vr.level(), scalar=True)
                    comp = LC.BreakVector((vr + C).rescale())
                    sg = LC.MakeVector([LC.sign_new2(c, "silu", bootstrapAfter=False) for c in comp])
                    one = LC.PlaintextInput(f"clamp_one_{name}", sg.scale(), sg.level(), scalar=True)
                    steps.append(sg + one)                      # 2 step(.), the 1/2 folds into the offset below
                xc = v
                for name, st in zip(("hi", "lo"), steps):
                    off = LC.getPlaintextInput(f"clamp_off_{name}_{v.level()}", v.scale(), v.level(), scalar=True)
                    half = LC.getPlaintextInput(f"clamp_half_{name}_{v.level()}", 2 * S, v.level(), scalar=True)
                    d = ((off - v) * half).doubleRescale()      # (+-R - v) / 2
                    d, st = align(d, st)
                    term = (d * st).relinearize()
                    term = term.doubleRescale() if term.scale() >= 2 * S + 2 * S else term.rescale()
                    xc, term = align(xc, term)
                    xc = xc + term if xc.scale() == term.scale() else xc
                xc = refresh(LC, xc, poly_levels(degree))
                a = poly(LC, xc, degree, "silu_poly")
                a = refresh(LC, a, 1 + 4)
            elif kind == "softclamp_poly":
                # sign-free saturating odd polynomial (degree 3 or 5) mapping [-16, 16] onto [-R, R], then F3
                v = refresh(LC, v, poly_levels(3))
                sc = poly(LC, v, softclamp, "softclamp")
                sc = refresh(LC, sc, poly_levels(degree))
                a = poly(LC, sc, degree, "silu_poly")
                a = refresh(LC, a, 1 + 4)
            elif kind == "relu2":
                v = refresh(LC, v, 19, cfg="b33_2")
                zero = LC.PlaintextInput("relu_zero", v.scale(), v.level(), scalar=True)
                a = LC.max_new_vec_short(v, zero, 0)
                a = refresh(LC, a, 2 + 1 + 4)
                a = mul(a, a)
            a, w_ = align(a, w)
            res = (a * w_).relinearize().rescale()
            res = down_to(res, 6)
            res = LC.BreakVector(res)
            LC.FunctionOutput("res0", res[0])
            LC.FunctionOutput("res1", res[1])
        LC.__dict__["__silu__function__"] = function
    return build


def gate_high(LC):
    """Run the gate (V) matmul at level 12 like up (W), so V leaves ffn_matmul_vw at level 8, not 2."""
    import inspect
    import textwrap
    src = textwrap.dedent(inspect.getsource(LC.ffn_matmul_vw_function))
    src = src.replace("            for _ in range(6):\n                x[i] = x[i].modswitch()\n", "            pass\n")
    ns = {}
    exec(src, LC.__dict__, ns)
    LC.ffn_matmul_vw_function = ns["ffn_matmul_vw_function"]


# ---------------------------------------------------------------- norms (RMSNorm replacements)
def norm_like(LC, *, kind, degree=None):
    """dyt: gamma * tanh(alpha x) (+ beta) per element, tanh as an odd-capable degree-d polynomial,
    gamma folded into the next weights; frozen: x * s with a public per-channel scale s."""
    S = LC.SCALE

    def build(norm_type):
        function = LC.CeriumFunction(f"rmsnorm_{norm_type}_1gpu", 1, 0)
        with function:
            x = [LC.CiphertextArgument(f"X{i}", 2 * S, 2) for i in range(16)]
            cfg = "b33_2" if kind == "dyt" else "b35_2"
            for i in range(0, 16, 2):
                x[i:i + 2] = LC.BreakVector(LC.bootstrap(LC.MakeVector(x[i:i + 2]), cfg, 19 if kind == "dyt" else 14))
            sf = LC.PlaintextInput(f"norm_{norm_type}_sf", 0, x[0].level(), scalar=True)
            x = [xx * sf for xx in x]
            ys = []
            for i in range(0, 16, 2):
                pair = LC.MakeVector(x[i:i + 2])
                if kind == "dyt":
                    pair = poly(LC, pair, degree, f"dyt_{norm_type}")
                    pair = refresh(LC, pair, 11)      # high degrees: bootstrap again to reach Q/K/V's level 13
                ys += LC.BreakVector(pair)
            for i, y in enumerate(ys):
                g = LC.PlaintextInput(f"norm_{norm_type}_scale{i}", S, y.level(), remapable=True)
                r = down_to(y * g, 13)
                LC.FunctionOutput(f"res{i}", r)
        LC.__dict__["__rmsnorm_function__"][norm_type] = function
    return build


# ---------------------------------------------------------------- registry
def _a0(LC, d, o):     # the rewrite of the reference (checked against the original's trace)
    use_softmax(LC)


def _recip(o):
    if "n" in o:
        return {"recip": "newton", "recip_iters": o["n"]}
    if "g" in o:
        return {"recip": "goldschmidt", "recip_iters": o["g"]}
    return {}


VARIANTS = {
    "reference": lambda LC, d, o: None,
    "A0": _a0,
    "A1": lambda LC, d, o: use_softmax(LC, use_max=False),
    "A2": lambda LC, d, o: use_softmax(LC, use_max=False, plus_one=True),
    "A3": lambda LC, d, o: use_softmax(LC, use_max=False, kernel="poly", degree=d, normalize=False),
    "A4": lambda LC, d, o: use_softmax(LC, use_max=False, kernel="relu", normalize=False),
    "A4sq": lambda LC, d, o: use_softmax(LC, use_max=False, kernel="relu", normalize=False, square=True),
    "P3A1": lambda LC, d, o: use_softmax(LC, use_max=False, softcap=d, **_recip(o)),
    "P3A2": lambda LC, d, o: use_softmax(LC, use_max=False, plus_one=True, softcap=d, **_recip(o)),
    "P3A0": lambda LC, d, o: use_softmax(LC, softcap=d, **_recip(o)),
    "A0he": lambda LC, d, o: use_softmax(LC, **_recip(o)),
    "A5": lambda LC, d, o: use_softmax(LC, use_max=False, kernel="poly", degree=2, normalize=False),
    "A6quad": lambda LC, d, o: use_softmax(LC, use_max=False, kernel="poly", degree=d or 2, normalize=True),
    "F1": lambda LC, d, o: (gate_high(LC), setattr(LC, "silu_function", silu_like(LC, kind="bilinear", v_level=8))),
    "F1boot": lambda LC, d, o: setattr(LC, "silu_function", silu_like(LC, kind="bilinear")),
    "F2": lambda LC, d, o: setattr(LC, "silu_function", silu_like(LC, kind="poly", degree=d)),
    "F3clamp": lambda LC, d, o: setattr(LC, "silu_function", silu_like(LC, kind="clamp_poly", degree=d)),
    "F3soft": lambda LC, d, o: setattr(LC, "silu_function", silu_like(LC, kind="softclamp_poly", degree=d,
                                                                         softclamp=o.get("s", 3))),
    "F2relu2": lambda LC, d, o: setattr(LC, "silu_function", silu_like(LC, kind="relu2")),
    "N1": lambda LC, d, o: setattr(LC, "rmsnorm_function", norm_like(LC, kind="dyt", degree=d)),
    "N2": lambda LC, d, o: setattr(LC, "rmsnorm_function", norm_like(LC, kind="frozen")),
}

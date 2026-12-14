"""Actual CKKS scales (and slot values) of a Cerium DSL function, from the program the DSL builds.

Cerium's DSL checks only nominal scales (28-bit units). The runner encodes every constant at an exact float
scale computed by hand from the prime chain (llama_runner.py get_*_inputs). This module wraps the DSL's term
constructors (cerium.compiler Function._make_*) and carries, for
every term of the tracked functions:
  lin    the natural log of its actual scale, as c + sum_k a_k u_k over the unknown log-scales u_k of the
         constants named in `free` (one unknown per name: the runner has one (value, scale) per name);
  m      (numeric mode, once every scale is a number) its message, value x actual scale, per slot.
Rules (Cerium's runtime): x multiplies scales; rescale at level l divides by Primes[l-1]; doubleRescale by
Primes[l-1] Primes[l-2]; modswitch, rotations, relinearization keep the scale; an add needs equal scales on
both sides (a constraint; with numbers, mismatched sides add messages as HE does); x + conj(x) keeps the
message and doubles the scale label (Cerium's convention: value Re x). A b35_2/b33_2 bootstrap keeps the
message and its scale (EvalMod works on the message mod Primes[0] Primes[1]) and returns Re / Im of x0 + x1
as two real ciphertexts, so a pair's second ciphertext must carry its values in the imaginary part.

The scale after each free bootstrap factor is an unknown of its own (the factor is derived from it), which
keeps the system well conditioned through long chains of squarings; each factor is then rounded to an exact
integer (it multiplies the message by round(scale)), site by site.

Solving (solve()): hard rows (every add, every target) must hold; soft rows fill the remaining freedom, in
priority order, each only if it is independent of the rows already taken:
  0 anchors given by the caller (e.g. exp's output scale, as Cerium picks it);
  1 (sf_rule "input") a bootstrap's input = the top two primes at its output level / its divisor `divs[sf]`,
    solved backward through whatever lies before it (exp's squarings, a Goldschmidt segment);
  2 a bootstrap's scale factor (a scalar at nominal scale 0, Cerium's `*_sf`) = its divisor (sf_rule "cerium"
    puts this first, as get_*_inputs does);
  3 the scale after a bootstrap and its factor = the top two primes at its level (canonical);
  4 any other multiplicative constant: the product, after the rescale(s) its nominal scale implies (28 -> 1
    prime, 56 -> 2), sits at the top two primes of its new level (softmax_80, array_max2_eighty, ...).
"""
import math
from fractions import Fraction

import numpy as np

SLOTS = 32768


def _embedding_index(slots):
    """Positions of the slots and of their conjugates among the N = 2 slots odd powers of zeta (5^j ordering)."""
    n2 = 4 * slots
    pw = np.array([pow(5, j, n2) for j in range(slots)])
    return (pw - 1) // 2, (n2 - pw - 1) // 2


def _evalmod(z, q0):
    """CKKS bootstrap's modular reduction as the sine it approximates, applied to the message's coefficients:
    c -> (q0 / 2 pi) sin(2 pi c / q0). z: the slot vector (message units)."""
    slots = len(z)
    N = 2 * slots
    pos, neg = _embedding_index(slots)
    w = np.zeros(N, complex)
    w[pos], w[neg] = z, np.conj(z)
    i = np.arange(N)
    coeff = (np.fft.fft(w) / N * np.exp(-1j * np.pi * i / N)).real     # m_i
    coeff = q0 / (2 * np.pi) * np.sin(2 * np.pi * coeff / q0)
    back = np.fft.ifft(coeff * np.exp(1j * np.pi * i / N)) * N           # m(zeta^(2t+1)) for t = 0..N-1
    return back[pos]


class FactorBelowOne(ValueError):
    """A bootstrap's factor came out < 1: its input must sit lower (a larger divisor)."""
    def __init__(self, sf, d):
        super().__init__(f"{sf}: scale factor {d:.4g} < 1")
        self.sf, self.d = sf, d


class Lin:
    __slots__ = ("c", "t")

    def __init__(self, c=0.0, t=None):
        self.c, self.t = float(c), {k: v for k, v in (t or {}).items() if v}

    def __add__(self, o):
        t = dict(self.t)
        for k, v in o.t.items():
            t[k] = t.get(k, 0) + v
        return Lin(self.c + o.c, t)

    def __sub__(self, o):
        return self + o.times(-1)

    def times(self, k):
        return Lin(self.c * k, {n: v * k for n, v in self.t.items()})

    def shift(self, d):
        return Lin(self.c + d, self.t)

    def value(self, sol):
        return self.c + sum(v * sol[k] for k, v in self.t.items())


class Node:
    __slots__ = ("lin", "level", "plain", "m", "name", "conj_of", "from_boot", "nominal", "scalar")

    def __init__(self, lin, level, plain=False, m=None, name=None):
        self.lin, self.level, self.plain, self.m, self.name = lin, level, plain, m, name
        self.conj_of, self.from_boot, self.nominal, self.scalar = None, False, None, False


def _expand(value):
    """A runner value (scalar, short periodic list, full slot vector) as an array broadcastable to SLOTS."""
    if np.isscalar(value):
        return np.array([[value]], dtype=complex)
    v = np.asarray(value, dtype=complex).ravel()
    return np.tile(v, SLOTS // len(v))[None, :] if len(v) < SLOTS else v[None, :SLOTS]


class Tracker:
    def __init__(self, Function, primes, known, free=(), sol=None, values=None, ct_inputs=None,
                 divs=None, tracked=lambda fn: True, sf_rule="input", boot_noise=0.0,
                 evalmod_sine=False, boot_noise_rel=0.0, sf_values=None):
        """known: name -> actual scale of fixed constants and ciphertext inputs/arguments; free: names solved
        for; sol: name -> log-scale (numeric mode, with known); values: name -> runner-style value (numeric
        mode); ct_inputs: name -> slot values of ciphertext inputs/arguments; divs: sf name -> divisor."""
        self.P, self.logP = primes, [math.log(p) for p in primes]
        self.known, self.free, self.sol = known, (free if hasattr(free, '__contains__') and not isinstance(free, (list, tuple)) else set(free)), sol
        self.values, self.ct_inputs = values or {}, ct_inputs or {}
        self.divs = divs if divs is not None else {}
        self.numeric = sol is not None or not bool(self.free)
        self.simulate = self.numeric and values is not None
        self.tracked = tracked
        self.nodes, self.keep = {}, []
        self.rows = []            # (Lin that must be 0, context)
        self.soft = []            # (priority, Lin that should be 0, context)
        self.boots = []           # bootstrap sites: input node, sf name
        self.outputs, self.marks, self.first_use, self.created = {}, {}, {}, set()
        self.derived = {}         # bootstrap scale factor -> (unknown scale after it, scale of its input)
        self.worst_modulus = (-1e9, None)
        self.quiet = False        # True: record no constraints (a sub-circuit kept as the runner wrote it)
        self.sf_rule = sf_rule
        self.sf_values = sf_values or {}   # a factor encoded as value v at scale d multiplies the message by round(v d)
        self.boot_noise_rel = boot_noise_rel   # noise sigma as a fraction of the site's largest message
        self.boot_noise = boot_noise   # fault injection: complex Gaussian noise (message units) at each bootstrap
        self.rng = np.random.default_rng(0)
        self.evalmod_sine = evalmod_sine   # bootstrap = (q0 / 2 pi) sin(2 pi c / q0) on every coefficient c    # "cerium": a bootstrap factor = its divisor; "input": its input = canon / divisor
        self._wrap(Function)

    # ---------------------------------------------------------------- helpers
    def scale_of(self, lin):
        return math.exp(lin.value(self.sol or {}))

    def _const(self, name, nominal, level, scalar):
        self.created.add(name)
        if name in self.free:
            lin = Lin(0.0, {name: 1.0})
        elif name in self.known:
            lin = Lin(math.log(self.known[name]))
        else:
            raise KeyError(f"constant {name}: neither known nor free")
        n = Node(lin, level, plain=True, name=name)
        n.nominal, n.scalar = nominal, scalar
        if self.simulate:
            if name not in self.values:
                raise KeyError(f"no value for constant {name}")
            v, s = _expand(self.values[name]), self.scale_of(lin)
            n.m = np.round(v.real * s) + 0j if scalar and not np.iscomplexobj(self.values[name]) else v * s
        return n

    def _ct(self, name, level):
        if name not in self.known:
            raise KeyError(f"ciphertext {name}: give its actual scale in known")
        n = Node(Lin(math.log(self.known[name])), level, name=name)
        if self.simulate:
            n.m = np.asarray(self.ct_inputs[name], dtype=complex).reshape(1, SLOTS) * self.known[name]
        return n

    def _check_modulus(self, n, ctx):
        if n.m is None or n.plain:
            return
        q = sum(self.logP[:n.level]) / math.log(2)
        mx = np.abs(n.m).max()
        r = (math.log2(mx) if mx > 0 else -1e9) - (q - 1)
        if r > self.worst_modulus[0]:
            self.worst_modulus = (r, ctx)

    def _eq(self, a, b, ctx):
        if not self.quiet:
            self.rows.append((a.lin - b.lin, ctx))

    def _same(self, n, src, level=None, m=None):
        r = Node(src.lin, src.level if level is None else level, src.plain, src.m if m is None else m, src.name)
        r.from_boot, r.nominal, r.scalar = src.from_boot, src.nominal, src.scalar
        return r

    def mark(self, name, term):
        self.marks[name] = self.nodes.get(id(getattr(term, "term", term)))

    def relabel(self, term, scale):
        """Restart the bookkeeping at a term, as the runner does where its hand-derived scale is a label (the
        message is kept, so the value read at that label is what Cerium computes)."""
        n = self.nodes[id(getattr(term, "term", term))]
        n.lin = Lin(math.log(scale))

    def anchor(self, term, scale, ctx, priority=0):
        n = self.nodes[id(getattr(term, "term", term))]
        self.soft.append((priority, n.lin.shift(-math.log(scale)), ctx))

    def target(self, node, scale, ctx):
        self.rows.append((node.lin.shift(-math.log(scale)), ctx))

    # ---------------------------------------------------------------- op rules
    def _wrap(self, F):
        T = self

        self._restore = []

        def wrap(name, rule):
            original = getattr(F, name)
            T._restore.append((F, name, original))

            def wrapper(self_, *a):
                result = original(self_, *a)
                if T.tracked(self_.name):
                    out = rule(self_, a, result)
                    if out is not None:
                        if isinstance(result, (list, tuple)):
                            for t, n in zip(result, out):
                                T.nodes[id(t)] = n
                                T.keep.append(t)
                        elif isinstance(result, dict):
                            for k, t in result.items():
                                T.nodes[id(t)] = out[k]
                                T.keep.append(t)
                        else:
                            T.nodes[id(result)] = out
                            T.keep.append(result)
                            if isinstance(out, Node):
                                T._check_modulus(out, f"{self_.name}:{name}@{out.level}")
                return result
            setattr(F, name, wrapper)

        N = lambda t: T.nodes[id(t)]  # noqa: E731

        wrap("_make_plaintext_input", lambda f, a, r: T._const(a[0], a[1], r.level, bool(a[3])))
        wrap("_make_repeated_plaintext_input", lambda f, a, r: T._const(a[0], a[1], r.level, False))
        wrap("_make_ciphertext_input", lambda f, a, r: T._ct(a[0], r.level))
        wrap("_make_ciphertext_argument", lambda f, a, r: T._ct(a[0], r.level))

        def mul(f, a, r):
            x, y = N(a[0]), N(a[1])
            for p, c in ((x, y), (y, x)):
                if p.plain and not c.plain and p.name in T.derived and T.sol is None:   # a factor used again
                    w, lin_in = T.derived[p.name]
                    T.rows.append((c.lin - lin_in, f"{f.name}: {p.name} reused: same input scale"))
                    return Node(Lin(0.0, {w: 1.0}), r.level)
                if p.plain and not c.plain and p.name in T.free and p.name not in T.first_use:
                    T.first_use[p.name] = (p.nominal, c.level, p.scalar, c.from_boot)
                    if p.nominal == 0 and p.scalar and c.from_boot:
                        site = T.boots[-1]
                        site["sf"] = p.name
                        canon = T.logP[c.level - 1] + T.logP[c.level - 2]
                        div = math.log(T.divs[p.name] if p.name in T.divs else 1.0)
                        if T.sol is None:   # the scale after the factor is its own unknown (see solve())
                            w = Lin(0.0, {"w:" + p.name: 1.0})
                            T.created.add("w:" + p.name)
                            T.derived[p.name] = ("w:" + p.name, site["in"].lin)
                            if T.sf_rule == "input":       # the bootstrap's input = top two primes / divisor
                                T.soft.append((1, site["in"].lin.shift(-canon + div), f"input of {p.name}'s bootstrap"))
                            # the factor = its divisor (get_*_inputs); in "input" mode this only fills what the
                            # inputs leave free (the last Goldschmidt pair, whose e is not bootstrapped again)
                            T.soft.append((2, (w - site["in"].lin).shift(-div), f"{p.name} = div"))
                            T.soft.append((3, w.shift(-canon), f"canonical after {p.name}"))
                            return Node(w, r.level)
                    else:   # Cerium's convention: after its rescale(s), the product sits at the top two primes
                        k = round((p.nominal or 0) / 28)
                        drop = sum(T.logP[c.level - 1 - j] for j in range(k))
                        top = T.logP[c.level - k - 1] + T.logP[c.level - k - 2]
                        T.soft.append((4, (c.lin + p.lin).shift(-drop - top), f"{p.name}: canonical product"))
            n = Node(x.lin + y.lin, r.level, x.plain and y.plain)
            if x.m is not None and y.m is not None:
                n.m = x.m * y.m
            return n
        wrap("_make_multiply", mul)

        def add(sign):
            def rule(f, a, r):
                x, y = N(a[0]), N(a[1])
                if y.conj_of is x or x.conj_of is y:
                    n = Node(x.lin.shift(math.log(2)), r.level, x.plain and y.plain)
                else:
                    T._eq(x, y, f"{f.name}: {'+' if sign > 0 else '-'} @{r.level} ({x.name or 'ct'}, {y.name or 'ct'})")
                    n = Node(x.lin, r.level, x.plain and y.plain)
                if x.m is not None and y.m is not None:
                    n.m = x.m + sign * y.m
                return n
            return rule
        wrap("_make_add", add(1))
        wrap("_make_subtract", add(-1))
        wrap("_make_negate", lambda f, a, r: T._same(r, N(a[0]), r.level, None if N(a[0]).m is None else -N(a[0]).m))

        def rot(direction):
            def rule(f, a, r):
                x = N(a[0])
                n = Node(x.lin, r.level)
                if x.m is not None:
                    n.m = np.roll(x.m, -direction * a[1], axis=-1)
                return n
            return rule
        wrap("_make_left_rotation", rot(1))
        wrap("_make_right_rotation", rot(-1))
        wrap("_make_rotate2", rot(1))

        def conj(f, a, r):
            x = N(a[0])
            n = Node(x.lin, r.level, m=None if x.m is None else np.conj(x.m))
            n.conj_of = x
            return n
        wrap("_make_conjugate", conj)
        wrap("_make_conjugate2", conj)

        def rescale(k):
            def rule(f, a, r):
                x = N(a[0])
                drop = [T.P[x.level - 1 - j] for j in range(k)]
                n = Node(x.lin.shift(-sum(math.log(p) for p in drop)), r.level)
                if x.m is not None:
                    n.m = x.m / math.prod(drop)
                return n
            return rule
        wrap("_make_rescale", rescale(1))
        wrap("_make_double_rescale", rescale(2))

        def relin(f, a, r):
            x = N(a[0])
            k = a[1] if len(a) > 1 and isinstance(a[1], int) else 0
            drop = [T.P[x.level - 1 - j] for j in range(k)]
            return Node(x.lin.shift(-sum(math.log(p) for p in drop)), r.level,
                        m=None if x.m is None else x.m / math.prod(drop))
        for name in ("_make_relinearize", "_make_relinearize2"):
            wrap(name, relin)

        def modswitch(f, a, r):
            return T._same(r, N(a[0]), r.level)
        wrap("_make_modswitch", modswitch)

        def vector(f, a, r):
            xs = [N(t) for t in a[0]]
            for x in xs[1:]:
                T._eq(xs[0], x, f"{f.name}: MakeVector @{r.level}")
            n = Node(xs[0].lin, r.level, all(x.plain for x in xs))
            n.from_boot = all(x.from_boot for x in xs)
            n.nominal, n.scalar = xs[0].nominal, False
            n.name = xs[0].name if n.plain else None
            if all(x.m is not None for x in xs):
                n.m = np.concatenate([np.broadcast_to(x.m, (1, max(x.m.shape[1] for x in xs))) for x in xs])
            return n
        wrap("_make_vector", vector)

        def extract(f, a, r):
            x = N(a[0])
            outs = []
            for i in range(len(r)):
                n = T._same(r[i], x, r[i].level, None if x.m is None else x.m[i:i + 1])
                outs.append(n)
            return outs
        wrap("_make_extract_vector", extract)

        def call(f, a, r):
            callee = a[0].name
            if not callee.startswith("bootstrap_"):
                raise NotImplementedError(f"call to {callee} inside a tracked function")
            x = N(a[1]["x"])
            site = {"in": x, "sf": None, "level": x.level}
            T.boots.append(site)
            outs = {}
            for k, t in r.items():
                n = Node(x.lin, t.level)
                n.from_boot = True
                if x.m is not None:
                    sigma = T.boot_noise + T.boot_noise_rel * float(np.abs(x.m).max())
                    if sigma and "noisy" not in site:
                        site["noisy"] = x.m + sigma * (T.rng.standard_normal(x.m.shape)
                                                              + 1j * T.rng.standard_normal(x.m.shape))
                    if T.evalmod_sine and "sine" not in site:
                        site["sine"] = _evalmod(site.get("noisy", x.m)[0], T.P[0] * T.P[1])[None, :]
                        ref = site.get("noisy", x.m)
                        site["sine_rel_err"] = float(np.abs(site["sine"] - ref).max() / np.abs(ref).max())
                    xm = site.get("sine", site.get("noisy", x.m))
                    n.m = (xm.real if k == "z0" else xm.imag) + 0j
                outs[k] = n
            return outs
        wrap("_make_function_call", call)

        def fout(f, a, r):
            T.outputs[a[0]] = N(a[1])
        wrap("_make_function_output", fout)

    def close(self):
        """Unwrap the DSL (a later Tracker wraps it afresh)."""
        for F, name, original in reversed(self._restore):
            setattr(F, name, original)
        self._restore = []

    # ---------------------------------------------------------------- solve
    def solve(self, tol=1e-9):
        """-> (sol: name -> log-scale, soft rows taken, hard rows left unsatisfied as (where, ratio)).
        Independence is decided exactly (the coefficients are small rationals: Fraction elimination); the
        right-hand sides (logs of primes) ride along in floats. A Goldschmidt chain multiplies coefficients by
        2^k per segment, which a floating-point rank test cannot tell from zero."""
        names = sorted(n for n in self.created if (n in self.free and n not in self.derived) or n.startswith("w:"))
        col = {k: i for i, k in enumerate(names)}

        def row(lin):
            return {col[k]: Fraction(a).limit_denominator(1 << 20) for k, a in lin.t.items()}, -lin.c

        hard = [row(lin) + (c,) for lin, c in self.rows]
        # factor rows (2) latest site first: where a later bootstrap's input leaves a pair free (the last
        # Goldschmidt e and y), the y factor takes its divisor and the e segment, which feeds y, takes the rest
        order = sorted(range(len(self.soft)), key=lambda i: (self.soft[i][0], -i if self.soft[i][0] == 2 else i))
        soft = [row(self.soft[i][1]) + (self.soft[i][0], self.soft[i][2]) for i in order]

        def assemble(fixed):
            basis = {}       # pivot column -> (row dict, rhs); every row's lowest column is its pivot

            def reduce(v, rhs):
                v = dict(v)
                while v:
                    p = min(v)
                    if p not in basis:
                        return v, rhs
                    bv, br = basis[p]
                    f = v[p] / bv[p]
                    for k, a in bv.items():
                        x = v.get(k, 0) - f * a
                        if x:
                            v[k] = x
                        else:
                            v.pop(k, None)
                    rhs -= float(f) * br
                return v, rhs

            def add(v, rhs):
                v, rhs = reduce(v, rhs)
                if v:
                    basis[min(v)] = (v, rhs)
                    return True
                return False

            for v, rhs, _ in hard + fixed:
                add(v, rhs)
            taken = []
            for v, rhs, prio, c in soft:
                if len(basis) == len(names):
                    break
                if add(v, rhs):
                    taken.append((prio, c))
            if len(basis) < len(names):
                loose = [names[i] for i in range(len(names)) if i not in basis]
                raise ValueError(f"under-determined scales ({len(names) - len(basis)} free): {loose}")
            x = np.zeros(len(names))
            for p in sorted(basis, reverse=True):       # back-substitution
                v, rhs = basis[p]
                x[p] = (rhs - sum(float(a) * x[k] for k, a in v.items() if k != p)) / float(v[p])
            return dict(zip(names, x)), taken

        # Each bootstrap scale factor (value 1 at scale d) multiplies the message by round(d): make every d an
        # exact integer, site by site in program order (later inputs depend on earlier factors).
        fixed, factors = [], {}
        sol, taken = assemble(fixed)
        for sf, (w, lin_in) in self.derived.items():
            d = math.exp(sol[w] - lin_in.value(sol))
            if d < 1:
                for sf2, (w2, l2) in self.derived.items():
                    print(f"  {sf2}: log2 factor {(sol[w2] - l2.value(sol)) / math.log(2):.3f}, log2 in "
                          f"{l2.value(sol) / math.log(2):.3f}, log2 after {sol[w2] / math.log(2):.3f}")
                raise FactorBelowOne(sf, d)
            k = round(math.log2(d))
            val = self.sf_values.get(sf, 1.0)
            d_int = 2.0 ** k if abs(d - 2.0 ** k) / d < 1e-9 and (2.0 ** k * val).is_integer() else round(d * val) / val
            v, rhs = row(Lin(0.0, {w: 1.0}) - lin_in)
            fixed.append((v, rhs + math.log(d_int), f"{sf} = {d_int:.0f}"))
            factors[sf] = d_int
            sol, taken = assemble(fixed)
        for sf, (w, lin_in) in self.derived.items():
            sol[sf] = sol[w] - lin_in.value(sol)
        self.factors = factors
        bad = [(c, math.exp(-(lin.value(sol)))) for lin, c in self.rows if abs(lin.value(sol)) > tol]
        return sol, taken, bad

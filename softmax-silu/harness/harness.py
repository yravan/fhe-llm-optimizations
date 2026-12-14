"""Plaintext quality harness: swap Llama-3.2-1B components for HE-friendly variants, measure WikiText-2 ppl.

Every non-polynomial op in a patched forward goes through `nl(site, x, kind)`:
  mode "exact"   -> the exact function
  mode "collect" -> exact, and record the input range of that site (component + layer)
  mode "he"      -> a low-degree polynomial / Newton / repeated-squaring stand-in fitted on the collected range
so "HE-realistic" quality is the same model with every remaining exp/recip/rsqrt/sigmoid/silu/tanh/relu replaced.
"""
import json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------------------------- context
class Ctx:
    def __init__(self):
        self.mode = "exact"      # exact | collect | he
        self.enabled = True      # False -> every patched module behaves like the unmodified model (teacher)
        self.stats = {}          # site -> {min, max, n, res: [tensors]}
        self.fits = {}           # site -> fitted stand-in (json-able)
        self.oor = {}            # site -> [n_out_of_calibrated_range, n]
        self.he = dict(poly_degree=8, exp_r_max=8, newton_tol=1e-3, recip_iters_max=16,
                       rsqrt_iters_max=24, margin=0.25, pos_factor=2.0, fit="uniform",
                       silu_mode="poly", silu_c_factor=2.0, sigmoid_fit="uniform", sigmoid_floor=1e-4,
                       profile="cheb", recip_wide=False, cap_poly4=False, cap_poly_range="cerium", cap_poly_deg=4)
        # recip_wide: under profile cerium, the softmax 1/x uses the wide-range Newton/Goldschmidt division on the
        # public bound (iterations to newton_tol, cap recip_iters_max) instead of Cerium's isqrt(sum/2)^2
        # profile "cerium": exp, softmax 1/x, RMSNorm 1/sqrt and SiLU use Cerium's circuits
        # (benchmarks/llama/llama_cerium.py + llama_runner.py constants); see CERIUM below
        # silu_mode: poly (one Chebyshev fit on the calibrated range) | piecewise (exact sign test at +-c: x / 0
        #   outside, Chebyshev on [-c, c] inside; c = silu_c_factor * max(|p0.1|, |p99.9|)) | perchannel (one
        #   Chebyshev fit per hidden channel on that channel's calibrated range; coefficients are plaintext vectors)
        # sigmoid_fit: uniform | relative (LSQ weighted by 1/(sigmoid(x)+floor)^2: accurate in the far negative tail)
        self.pen = None          # training: accumulated gate range penalty (set to 0.0 to enable)
        # margin: poly kinds fit on [min, max] widened by margin*width each side; exp lower end 2x the calibrated
        # min; recip/rsqrt on [min/pos_factor, max*pos_factor] (or a public bound, e.g. softmax denominator <= n)
        self.headmass = False    # reference collect pass also measures attention mass outside windows (A7)
        self.pattern = {}
        self.bos_exact = True    # see nl(bos=True)
        self.he_kinds = None
        self.he_obs = {}         # site -> [min, max] of inputs seen under HE on the eval set
        self.anneal = 1.0
        self.f3diag = {}         # "<mode>.L<l>" -> [n beyond R, n, max |gate|] for F3 layers (eval only)        # F0anneal mixing weight (training schedule sets it; 1 = bilinear)     # None = every kind gets its HE stand-in; else only these kinds (breakdown)        # layer -> [sum p, sum p^2, count] of the reference attention matrices (P1)

CTX = Ctx()

EXACT = dict(exp=torch.exp, recip=torch.reciprocal, rsqrt=torch.rsqrt, sigmoid=torch.sigmoid,
             silu=F.silu, tanh=torch.tanh, relu=F.relu)
EXACT_NP = dict(sigmoid=lambda x: 1 / (1 + np.exp(-x)), silu=lambda x: x / (1 + np.exp(-x)),
                tanh=np.tanh, relu=lambda x: np.maximum(x, 0))
POLY_KINDS = set(EXACT_NP)


def record(site, x):
    x = x.detach().float().flatten()
    s = CTX.stats.setdefault(site, dict(min=math.inf, max=-math.inf, n=0, res=[], nonfinite=0))
    fin = torch.isfinite(x)
    s["nonfinite"] += (~fin).sum().item()
    x = x[fin]
    if x.numel() == 0:
        return
    s["min"] = min(s["min"], x.min().item())
    s["max"] = max(s["max"], x.max().item())
    s["n"] += x.numel()
    k = min(x.numel(), 32768)
    s["res"].append(x[torch.randint(0, x.numel(), (k,), device=x.device)].cpu())


def summarize(site):
    s = CTX.stats[site]
    out = dict(min=s["min"], max=s["max"], n=s["n"], nonfinite=s.get("nonfinite", 0))
    if s["res"]:
        r = torch.cat(s["res"])
        if r.numel() > 4_000_000:
            r = r[torch.randperm(r.numel())[:4_000_000]]
        qs = [0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]
        for q, v in zip(qs, torch.quantile(r, torch.tensor(qs)).tolist()):
            out[f"p{q*100:g}"] = v
        out["absmax"] = max(abs(s["min"]), abs(s["max"]))
    for k, v in s.items():
        if k.startswith("head_"):
            out[k] = v.tolist()
        if k.startswith("out_"):
            out[k] = v.tolist() if torch.is_tensor(v) else v
    if "ch_glu_abs_sum" in s:   # kept as a list for structured pruning (W arms)
        out["ch_glu_abs_mean"] = (s["ch_glu_abs_sum"] / max(s["ch_glu_n"], 1)).tolist()
    if "ch_min" in s:   # per-channel breakdown
        amax = torch.maximum(s["ch_min"].abs(), s["ch_max"].abs())
        out["channels"] = int(amax.numel())
        for thr in (4, 8, 15, 50):
            out[f"channels_absmax_gt{thr}"] = int((amax > thr).sum())
        top = amax.topk(min(10, amax.numel()))
        out["top_channels"] = [[int(i), round(float(v), 2)] for v, i in zip(top.values, top.indices)]
        out["channel_absmax_p50_p99"] = [float(amax.median()), float(amax.quantile(0.99))]
    return out


def cheb_fit(kind, lo, hi, deg, samples=None, uniform_share=0.1, rel_floor=None):
    """Chebyshev LSQ on [lo, hi]. samples=None: uniform grid. Else weighted by the calibration distribution
    (the samples), plus a uniform grid carrying `uniform_share` of the weight so the tails stay bounded."""
    xs = np.linspace(lo, hi, 4001)
    w = np.ones_like(xs)
    if samples is not None:
        smp = np.asarray(samples, dtype=np.float64)
        w = np.concatenate([np.full(len(smp), (1 - uniform_share) / len(smp)), np.full(len(xs), uniform_share / len(xs))])
        xs = np.concatenate([smp, xs])
    ys = EXACT_NP[kind](xs)
    if rel_floor is not None:   # relative-error LSQ: weight 1 / (|y| + floor)^2
        w = w / (np.abs(ys) + rel_floor) ** 2
    t = (2 * xs - lo - hi) / (hi - lo)
    c = np.polynomial.chebyshev.chebfit(t, ys, deg, w=np.sqrt(w))
    err = np.abs(np.polynomial.chebyshev.chebval(t, c) - ys)
    out = dict(max_abs_err_on_range=float(err[-4001:].max()))
    if rel_floor is not None:
        out["max_abs_err_below_0"] = float(err[-4001:][xs[-4001:] < 0].max()) if (xs[-4001:] < 0).any() else 0.0
    if samples is not None:
        out["rms_err_on_calib"] = float(np.sqrt((err[:-4001] ** 2).mean()))
    return c.tolist(), out


# s(x) = a x + b x^3 with s(16) = 6 and s'(16) = 0: a = 9/16 (slope 0.5625 at 0), b = -3/4096. Monotone on [-16, 16].
SOFT_A, SOFT_B = 9 / 16, -3 / 4096


def cheb_eval_vec(coef, lo, hi, x):
    """coef (d+1,) or (channels, d+1): per-channel coefficients broadcast over the last dim."""
    t = (2 * x - (lo + hi)) / (hi - lo)
    if coef.dim() == 1:
        return cheb_eval(list(coef.unbind(0)), lo, hi, x)
    b1 = torch.zeros_like(t); b2 = torch.zeros_like(t)
    for c in range(coef.shape[1] - 1, 0, -1):
        b1, b2 = 2 * t * b1 - b2 + coef[:, c], b1
    return t * b1 - b2 + coef[:, 0]


def cheb_eval(coef, lo, hi, x):
    t = (2 * x - (lo + hi)) / (hi - lo)
    b1 = torch.zeros_like(t)
    b2 = torch.zeros_like(t)
    for c in reversed(coef[1:]):
        b1, b2 = 2 * t * b1 - b2 + c, b1
    return t * b1 - b2 + coef[0]


# Cerium's circuits (benchmarks/llama/llama_cerium.py and llama_runner.py):
#  exp(x)   = (1 + x/2^7)^(2^7)                                    exp(), ITERS = 7
#  1/sum    = isqrt(sum/2)^2 / 2, isqrt by Newton y <- y(1.5 - 0.5 x y^2), y0 = 0.2, 6 steps   inverse_sqrt2, ISQRT_DIV=2
#  RMSNorm  1/sqrt(v) = isqrt(v/DIV)/sqrt(DIV), DIV = 0.01 (2 for layers > 28), isqrt: y0 = 2 exp~(-(x/2 + 0.2)) + 0.2
#           with exp~ = (1 + t/2^7)^(2^7), then 10 Newton steps     inverse_sqrt + get_rmsnorm_inputs (DIV1/DIV2, oneByN);
#           identical to the team's plaintext reference llama_models/models/llama3/model_packed.py (_norm, inv_sqrt)
#  SiLU     3 signs of (v + 8)/50, (v + 4)/50, (v - 4)/50, sign = f3n(f3(g3(g3(t)))) (deg-7 odd pieces);
#           0 below -8, P(v) on [-8, -4], Q(v) on [-4, 4], v above 4                         silu_internal, get_silu_inputs
CERIUM_G3 = {1: 4589 / 2**10, 3: -16577 / 2**10, 5: 25614 / 2**10, 7: -12860 / 2**10}
CERIUM_F3 = {1: 35 / 16, 3: -35 / 16, 5: 21 / 16, 7: -5 / 16}
CERIUM_P = [-0.3067541139982155, -0.0819767021525476, -0.0055465625580307]
CERIUM_Q = {0: 0.0085064025895951, 1: 0.5, 2: 0.2281430841728270, 4: -0.011113046708173, 6: 0.0002743776353465}


_CAP4 = {}


# the coefficients used by the Cerium GPU variants (softmax-silu/cerium/variants), fit on |A| <= 0.29778
CAP4_CERIUM = {12.0: [0.0, 0.868493378, 0.0, -4.750320536, 0.0]}
# degree 7, least squares to 12 tanh(s/12) on |s| <= 40 with p' >= 0 (cerium-e2e.md, "recalibrated on WikiText")
CAP7_CERIUM = {12.0: [0.0, 0.87673593, 0.0, -6.48950573, 0.0, 27.3258817, 0.0, -41.5812084]}


def cap_poly4(c, smax=23.82):
    """Degree-4 power-basis least-squares fit of (c/80) tanh(80 A / c) on |s| <= smax (A = s/80), the cerium-e2e
    lane's soft-cap. At Cerium's range (smax = 23.82) the GPU variants' coefficients are used where given."""
    if abs(smax - 23.82) < 1e-6 and float(c) in CAP4_CERIUM:
        return CAP4_CERIUM[float(c)]
    key = (float(c), round(smax, 3))
    if key not in _CAP4:
        A = np.linspace(-smax / 80, smax / 80, 4001)
        _CAP4[key] = np.polyfit(A, (c / 80) * np.tanh(80 * A / c), 4)[::-1].tolist()
    return _CAP4[key]


def cerium_sign(t):
    def odd(t, c):
        t2 = t * t
        return t * (c[1] + t2 * (c[3] + t2 * (c[5] + t2 * c[7])))
    for c in (CERIUM_G3, CERIUM_G3, CERIUM_F3, CERIUM_F3):
        t = odd(t, c)
    return t


def cerium_silu(v):
    s0, s1, s2 = cerium_sign((v + 8) / 50), cerium_sign((v + 4) / 50), cerium_sign((v - 4) / 50)
    b1, b2, b3 = (s0 - s1) / 2, (s1 - s2) / 2, (s2 + 1) / 2
    v2 = v * v
    P = CERIUM_P[0] + CERIUM_P[1] * v + CERIUM_P[2] * v2
    Q = CERIUM_Q[0] + CERIUM_Q[1] * v + v2 * (CERIUM_Q[2] + v2 * (CERIUM_Q[4] + v2 * CERIUM_Q[6]))
    return b1 * P + b2 * Q + b3 * v


def fit_site(site, kind, bound=None):
    st, he = CTX.stats.get(site, dict(min=math.nan, max=math.nan)), CTX.he
    a, b = st["min"], st["max"]
    m = he["margin"]
    cer_kinds = ("exp", "rsqrt", "silu") + (() if he.get("recip_wide") else ("recip",))
    if he["profile"] == "cerium" and kind in cer_kinds and math.isfinite(a):
        fit = dict(kind=kind + "_cerium", calib_min=a, calib_max=b)
        if kind == "rsqrt":
            # Cerium/team reference: DIV = 0.01 (2 for layers > 28; tuned for Llama-3.1-8B). Newton from
            # y0(x) = 2 exp(-(x/2+0.2)) + 0.2 diverges once x y0^2 > 3, i.e. x = v/DIV > ~75, so the public
            # prescale is raised to keep the calibrated max inside the basin with 2x headroom (recorded).
            import re
            mm = re.search(r"\.L(\d+)\.", site)
            ref_div = 2.0 if (mm and int(mm.group(1)) > 28) else 0.01
            fit["div_reference"] = ref_div
            fit["div"] = max(ref_div, 2 * b / 75)
            fit["exact_final_norm"] = site.startswith("norm.final")   # Cerium's program is one block
        if kind == "silu" and st.get("res"):
            r = torch.cat(st["res"])
            fit["frac_abs_gt_50"] = float((r.abs() > 50).float().mean())   # sign inputs leave [-1, 1]
            fit["frac_lt_-8"] = float((r < -8).float().mean())
        if kind == "recip":
            fit["note"] = "isqrt Newton from 0.2 converges only for sum/2 < 75 (T=128 program)"
        CTX.fits[site] = fit
        return fit
    if not (math.isfinite(a) and math.isfinite(b)):
        fit = dict(kind="invalid", reason="no finite calibration inputs (exact model already non-finite)")
    elif kind == "silu" and he["silu_mode"] == "piecewise":
        r = torch.cat(st["res"])
        q = torch.quantile(r[torch.randperm(r.numel())[:1000000]], torch.tensor([0.001, 0.999])).tolist()
        c = he["silu_c_factor"] * max(abs(q[0]), abs(q[1]))
        coef, err = cheb_fit("silu", -c, c, he["poly_degree"])
        fit = dict(kind="silu_pw", method="exact sign at +-c, Chebyshev LSQ inside", degree=he["poly_degree"],
                   c=c, lo=-c, hi=c, coef=coef, **err, frac_outside=float(((r < -c) | (r > c)).float().mean()))
    elif kind == "silu" and he["silu_mode"] == "perchannel":
        lo_c, hi_c = st["ch_min"].double().numpy(), st["ch_max"].double().numpy()
        wd = np.maximum(hi_c - lo_c, 1e-6)
        lo_c, hi_c = lo_c - m * wd, hi_c + m * wd
        t = np.linspace(-1, 1, 2001)
        V = np.polynomial.chebyshev.chebvander(t, he["poly_degree"])
        X = lo_c[None, :] + (t[:, None] + 1) / 2 * (hi_c - lo_c)[None, :]
        Y = X / (1 + np.exp(-X))
        C = np.linalg.lstsq(V, Y, rcond=None)[0]                     # (deg+1, channels)
        err = np.abs(V @ C - Y).max(0)
        fit = dict(kind="silu_pc", method="per-channel Chebyshev LSQ uniform", degree=he["poly_degree"],
                   coef_t=torch.tensor(C, dtype=torch.float32), lo_t=torch.tensor(lo_c, dtype=torch.float32),
                   hi_t=torch.tensor(hi_c, dtype=torch.float32), max_abs_err_median_channel=float(np.median(err)),
                   max_abs_err_worst_channel=float(err.max()), range_width_median=float(np.median(hi_c - lo_c)),
                   range_width_max=float((hi_c - lo_c).max()))
    elif kind in POLY_KINDS:
        w = max(b - a, 1e-6)
        lo, hi = a - m * w, b + m * w
        smp = None
        if he["fit"] == "weighted":
            r = torch.cat(st["res"])
            smp = r[torch.randperm(r.numel())[:20000]].double().numpy()
        rel = he["sigmoid_floor"] if (kind == "sigmoid" and he["sigmoid_fit"] == "relative") else None
        coef, err = cheb_fit(kind, lo, hi, he["poly_degree"], smp, rel_floor=rel)
        meth = f"chebyshev_lsq_{he['fit']}" + ("_relative" if rel else "")
        fit = dict(kind=kind, method=meth, degree=he["poly_degree"], lo=lo, hi=hi, coef=coef, **err)
    elif kind == "exp":
        lo = 2 * a if a < 0 else a - 1
        r = min(max(math.ceil(math.log2(max(-lo, 1.0))), 1), he["exp_r_max"])
        fit = dict(kind="exp", method="(1+x/2^r)^(2^r)", r=r, degree=2 ** r, lo=lo, hi=b, calib_min=a)
    elif kind in ("recip", "rsqrt"):
        f_ = he["pos_factor"]
        lo, hi = max(a / f_, 1e-12), b * f_
        if bound is not None:
            lo, hi = max(lo, bound[0]), bound[1]   # a guaranteed (public) upper bound replaces the margin
        y0 = 2 / (lo + hi) if kind == "recip" else math.sqrt(2 / (lo + hi))
        grid = np.geomspace(lo, hi, 4000)
        y = np.full_like(grid, y0)
        cap = he["recip_iters_max" if kind == "recip" else "rsqrt_iters_max"]
        target = 1 / grid if kind == "recip" else 1 / np.sqrt(grid)
        iters = 0
        while iters < cap and np.abs(y / target - 1).max() > he["newton_tol"]:
            y = y * (2 - grid * y) if kind == "recip" else y * (3 - grid * y * y) / 2
            iters += 1
        fit = dict(kind=kind, method="newton", y0=y0, iters=iters, lo=lo, hi=hi,
                   max_rel_err_on_range=float(np.abs(y / target - 1).max()), public_bound=bound)
    CTX.fits[site] = fit
    return fit


def eval_fit(fit, x):
    k = fit["kind"]
    if k == "invalid":
        return torch.full_like(x, math.nan)
    if k == "exp_cerium":
        y = 1 + x / 128
        for _ in range(7):
            y = y * y
        return y
    if k == "recip_cerium":   # ISQRT_DIV = 2 at T = 128; scaled with the (public) row length beyond 128 [I]
        h = x / (2 * max(1.0, x.shape[-2] / 128))
        y = torch.full_like(x, 0.2)
        for _ in range(6):
            y = y * (1.5 - 0.5 * h * y * y)
        return y * y / (2 * max(1.0, x.shape[-2] / 128))
    if k == "rsqrt_cerium":
        if fit.get("exact_final_norm"):
            return torch.rsqrt(x)
        div = fit.get("div", 0.01)
        w = x / div
        e = 1 - (w * 0.5 + 0.2) / 128
        for _ in range(7):
            e = e * e
        y = 2 * e + 0.2
        for _ in range(10):
            y = y * (3 - w * y * y) * 0.5
        return y / math.sqrt(div)
    if k == "silu_cerium":
        return cerium_silu(x)
    if k in POLY_KINDS:
        return cheb_eval(fit["coef"], fit["lo"], fit["hi"], x)
    if k == "silu_pw":
        p = cheb_eval(fit["coef"], fit["lo"], fit["hi"], x.clamp(-fit["c"], fit["c"]))
        return torch.where(x > fit["c"], x, torch.where(x < -fit["c"], torch.zeros_like(x), p))
    if k == "silu_pc":
        C = fit["coef_t"].to(x.device)
        lo, hi = fit["lo_t"].to(x.device), fit["hi_t"].to(x.device)
        t = (2 * x - (lo + hi)) / (hi - lo)
        b1 = torch.zeros_like(t); b2 = torch.zeros_like(t)
        for c in reversed(range(1, C.shape[0])):
            b1, b2 = 2 * t * b1 - b2 + C[c], b1
        return t * b1 - b2 + C[0]
    if k == "exp":
        y = 1 + x / 2 ** fit["r"]
        for _ in range(fit["r"]):
            y = y * y
        return y
    y = torch.full_like(x, fit["y0"])
    for _ in range(fit["iters"]):
        y = y * (2 - x * y) if k == "recip" else y * (3 - x * y * y) / 2
    return y


def nl(site, x, kind, valid=None, bound=None, bos=False):
    """bos=True for (B, T, D) activations: position 0 is always BOS, whose hidden state is public and identical for
    every input, so the server computes it in the clear; it is left out of the range and kept exact."""
    if bos and CTX.bos_exact and x.dim() == 3 and x.size(1) > 1:
        return torch.cat([EXACT[kind](x[:, :1]), nl(site, x[:, 1:], kind, valid, bound)], 1)
    if CTX.mode == "collect":
        record(site, x if valid is None else x[valid.expand_as(x)])
    if CTX.mode != "he" or (CTX.he_kinds is not None and kind not in CTX.he_kinds):
        return EXACT[kind](x)
    fit = CTX.fits.get(site) or fit_site(site, kind, bound)
    st = CTX.stats.get(site, dict(min=math.nan, max=math.nan))
    xv = x if valid is None else x[valid.expand_as(x)]
    o = CTX.oor.setdefault(site, [0, 0])
    o[0] += ((xv < st["min"]) | (xv > st["max"])).sum().item()
    o[1] += xv.numel()
    if xv.numel():   # observed input range on the eval set under HE (e.g. softmax row sums incl. the floor)
        ob = CTX.he_obs.setdefault(site, [math.inf, -math.inf])
        ob[0] = min(ob[0], float(xv.min())); ob[1] = max(ob[1], float(xv.max()))
    return eval_fit(fit, x.float()).to(x.dtype)


# ----------------------------------------------------------------------------------------------- attention
def repeat_kv(x, n):
    return x if n == 1 else x.repeat_interleave(n, dim=1)


def he_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    var = getattr(module, "he_attn", "A0")
    k = repeat_kv(key, module.num_key_value_groups)
    v = repeat_kv(value, module.num_key_value_groups)
    if not CTX.enabled or (var == "A0" and CTX.mode == "exact"):
        out = F.scaled_dot_product_attention(query, k, v, is_causal=True, scale=scaling)
        return out.transpose(1, 2).contiguous(), None
    L = module.layer_idx
    B, H, T, D = query.shape
    dev = query.device
    s = (query.float() @ k.float().transpose(-1, -2)) * scaling
    ii = torch.arange(T, device=dev)
    causal = ii[:, None] >= ii[None, :]                      # T,T
    n = (ii + 1).float()[:, None]                           # keys per row (public)
    site = f"attn.L{L}"
    if CTX.mode == "collect":
        record(site + ".score", s[causal.expand_as(s)])
        hm = s.masked_fill(~causal, -math.inf).amax(dim=(0, 2, 3)).cpu()
        st = CTX.stats[site + ".score"]
        st["head_max"] = torch.maximum(st.get("head_max", hm), hm)

    if CTX.pen is not None and getattr(module, "he_score_pen", None):   # raw-score range penalty (training)
        CTX.pen = CTX.pen + getattr(module, "he_score_pen_w", 1.0) * \
            F.relu(s.abs() - module.he_score_pen).pow(2).masked_fill(~causal, 0.0).mean()
    if getattr(module, "he_cap", None):                     # P3 logit soft-capping: cap * tanh(s / cap)
        cap = module.he_cap
        deg7 = getattr(module, "he_cap_poly_train", None) == "deg7" or CTX.he.get("cap_poly_deg") == 7
        if (getattr(module, "he_cap_poly_train", None) or (CTX.mode == "he" and CTX.he.get("cap_poly4"))) and deg7:
            c7 = CAP7_CERIUM[float(cap)]                     # the GPU variants' degree-7 cap, monotone on |s| <= 40
            A = s / 80
            A2 = A * A
            s = 80 * A * (c7[1] + A2 * (c7[3] + A2 * (c7[5] + A2 * c7[7])))
            CTX.fits.setdefault(site + ".cap7", dict(kind="cap_poly7", cap=cap, coef=c7))
        elif CTX.mode == "he" and CTX.he.get("cap_poly4"):   # the degree-4 power-basis cap Cerium evaluates
            if CTX.he.get("cap_poly_range") == "calib":     # fit on this layer's calibrated |s| (public bound)
                st_ = CTX.stats.get(site + ".score", {})
                smax = 1.05 * max(abs(st_.get("min", 23.8)), abs(st_.get("max", 23.8)), 23.8)
            else:                                           # Cerium's fit range: |s| <= 23.8 (Llama-3.1-8B scores)
                smax = 23.82
            c4 = cap_poly4(cap, smax)
            CTX.fits.setdefault(site + ".cap4", dict(kind="cap_poly4", cap=cap, smax=smax, coef=c4))
            A = s / 80
            s = 80 * (c4[1] * A + c4[3] * A ** 3 + c4[2] * A * A + c4[4] * A ** 4 + c4[0])
        else:
            s = cap * nl(site + ".tanh", (s / cap).masked_fill(~causal, 0.0), "tanh", causal)
    if getattr(module, "he_local", None) is not None:      # window + sinks on the selected heads (any variant)
        W, sinks = module.he_window, module.he_sinks
        local = (ii[:, None] - ii[None, :] < W) | (ii[None, :] < sinks)
        causal = torch.where(module.he_local[:, None, None].to(dev), causal & local, causal)  # H,T,T
        n = causal.sum(-1, keepdim=True).float()          # keys per row, per head (public)
    if var in ("A0", "A7", "A1", "P1"):
        allowed = causal
        if var == "A1":
            x = s - module.he_shift.float()[:, None, None]
        else:
            x = s - s.masked_fill(~allowed, -math.inf).amax(-1, keepdim=True)
        x = x.masked_fill(~allowed, 0.0)
        e = nl(site + ".exp", x, "exp", allowed) * allowed
        bound = (1.0, 512.0)                                # max-shifted: 1 <= sum <= n <= 512 (public)
        if var == "A1":   # public shift: no bound unless logits are soft-capped (then sum <= n e^(cap - c))
            cap = getattr(module, "he_cap", None)
            bound = (1e-12, 512.0 * math.exp(cap - module.he_shift.min().item())) if cap else None
        p = e * nl(site + ".recip", e.sum(-1, keepdim=True), "recip", bound=bound)
        if CTX.headmass and var == "A0":
            acc = CTX.pattern.setdefault(L, [0, 0, 0])
            acc[0] = acc[0] + p.sum(0); acc[1] = acc[1] + (p * p).sum(0); acc[2] += B
            for W in (64, 128):
                far = causal & ~((ii[:, None] - ii[None, :] < W) | (ii[None, :] < 4))
                rows = (ii >= W).float()[:, None]
                mass = (p * far * rows).sum(dim=(0, 2, 3)).cpu() / max(B * (T - W), 1)
                st = CTX.stats.setdefault(f"{site}.headmass", dict(min=0, max=0, n=0, res=[]))
                st[f"head_mass_outside_w{W}"] = st.get(f"head_mass_outside_w{W}", 0) + mass
    elif var == "A2":    # softmax_k: exp(s) / (k + sum exp(s)), no shift; k = 1 is softmax_1 (null key with logit ln k)
        kf = float(getattr(module, "he_k", 1.0))
        if CTX.mode == "he":
            x = s.masked_fill(~causal, 0.0)
            e = nl(site + ".exp", x, "exp", causal) * causal
            cap = getattr(module, "he_cap", None)
            bound = (kf, kf + 512.0 * math.exp(cap)) if cap else None   # soft-capped: k <= d <= k + n e^cap
            p = e * nl(site + ".recip", kf + e.sum(-1, keepdim=True), "recip", bound=bound)
        else:
            if CTX.mode == "collect":
                record(site + ".exp", s[causal.expand_as(s)])
            z = s.masked_fill(~causal, -math.inf)
            m = z.amax(-1, keepdim=True).clamp(min=math.log(kf))
            e = torch.exp(z - m)
            d = kf * torch.exp(-m) + e.sum(-1, keepdim=True)
            if CTX.mode == "collect":
                record(site + ".recip", (torch.log(d) + m).clamp(max=80).exp())
            p = e / d
    elif var == "A3":                                       # sigmoid(s - log n)
        x = (s - torch.log(n)).masked_fill(~causal, 0.0)
        p = nl(site + ".sigmoid", x, "sigmoid", causal) * causal
    elif var in ("A4", "A4sq"):                             # relu(s)/n, relu(s)^2/n
        r = nl(site + ".relu", s.masked_fill(~causal, 0.0), "relu", causal)
        p = (r if var == "A4" else r * r) * causal / n
    elif var == "A5":                                       # (s + c_h)^2 / n
        p = (s + module.he_c.float()[:, None, None]) ** 2 * causal / n
    elif var == "A6":                                       # Based 2nd-order Taylor: (1 + s + s^2/2) / sum
        f = (1 + s + s * s / 2) * causal
        p = f * nl(site + ".recip", f.sum(-1, keepdim=True), "recip")
    else:
        raise ValueError(var)
    if getattr(module, "he_fixed", None) is not None:      # hard-coded heads: fixed public attention matrix
        p = torch.where(module.he_fixed[:, None, None], module.he_P[:, :T, :T], p)
    out = p.to(v.dtype) @ v
    return out.transpose(1, 2).contiguous(), None


# ----------------------------------------------------------------------------------------------- FFN / norm
def mlp_forward(self, x):
    g, u = self.gate_proj(x), self.up_proj(x)
    var, site = self.he_ffn, f"ffn.L{self.he_layer}"
    if CTX.enabled and CTX.pen is not None and getattr(self, "he_clip_c", None):   # gate range penalty (training)
        CTX.pen = CTX.pen + F.relu(g[:, 1:].float().abs() - self.he_clip_c).pow(2).mean()
    if CTX.enabled and CTX.mode == "collect" and var in ("F0", "F0clamp"):        # per-channel range (non-BOS)
        gg = g[:, 1:].detach().float().reshape(-1, g.size(-1))
        if var == "F0clamp":
            gg = gg.clamp(-self.he_clip_c, self.he_clip_c)
        st = CTX.stats.setdefault(site + ".silu", dict(min=math.inf, max=-math.inf, n=0, res=[], nonfinite=0))
        cmn, cmx = gg.amin(0).cpu(), gg.amax(0).cpu()
        st["ch_min"] = torch.minimum(st["ch_min"], cmn) if "ch_min" in st else cmn
        st["ch_max"] = torch.maximum(st["ch_max"], cmx) if "ch_max" in st else cmx
        glu = (F.silu(g[:, 1:].float()) * u[:, 1:].float()).abs().reshape(-1, g.size(-1))
        st["ch_glu_abs_sum"] = st.get("ch_glu_abs_sum", 0) + glu.sum(0).cpu()
        st["ch_glu_n"] = st.get("ch_glu_n", 0) + glu.shape[0]
        tmax = g[:, 1:].detach().float().abs().amax(-1)                     # (B, T-1) per-token max |g|
        for thr in (4, 8, 15, 50):
            st[f"out_tokens_gt{thr}"] = st.get(f"out_tokens_gt{thr}", 0) + int((tmax > thr).sum())
        st["out_tokens"] = st.get("out_tokens", 0) + tmax.numel()
        pos = (tmax > 8).sum(0).cpu()                                        # by position (1..T-1)
        st["out_pos_gt8"] = st["out_pos_gt8"] + pos if "out_pos_gt8" in st and len(st["out_pos_gt8"]) == len(pos) else pos
    if not CTX.enabled or var == "F0":
        a = F.silu(g) if not CTX.enabled else nl(site + ".silu", g, "silu", bos=True)
    elif var == "F0clamp":                                  # SiLU of the gate clamped to a public range [-c, c]
        gc = torch.cat([g[:, :1], g[:, 1:].clamp(-self.he_clip_c, self.he_clip_c)], 1)
        a = nl(site + ".silu", gc, "silu", bos=True)
    elif var == "F1" or (var == "F0anneal" and CTX.anneal >= 1):
        a = g
    elif var == "F0anneal":                                  # SiLU -> identity: (1 - lam) silu(g) + lam g
        a = (1 - CTX.anneal) * F.silu(g) + CTX.anneal * g
    elif var == "F3":
        if self.he_last_signs:                               # last layer keeps the (Cerium) sign SiLU
            a = nl(site + ".silu", g, "silu", bos=True)
        else:
            coef = self.he_coef.float()
            f = lambda z: cheb_eval_vec(coef, -self.he_R, self.he_R, z)
            gf = g.float()
            if not torch.is_grad_enabled():   # diagnostics: how often the gate leaves the public input range
                ga = gf[:, 1:].abs()
                thr = getattr(self, "he_in_range", self.he_R)
                dg = CTX.f3diag.setdefault(f"{CTX.mode}.L{self.he_layer}", [0, 0, 0.0])
                dg[0] += int((ga > thr).sum()); dg[1] += ga.numel(); dg[2] = max(dg[2], float(ga.max()))
            if getattr(self, "he_f3_soft", False):    # odd degree-3 soft clamp [-16, 16] -> [-6, 6] (cost lane option 2)
                gf = SOFT_A * gf + SOFT_B * gf * gf * gf
            if getattr(self, "he_f3_clamp", False):   # hard clamp to the public range before the polynomial
                gf = gf.clamp(-self.he_R, self.he_R)
            a = torch.utils.checkpoint.checkpoint(f, gf, use_reentrant=False) if torch.is_grad_enabled() else f(gf)
            a = torch.cat([F.silu(g[:, :1].float()), a[:, 1:]], 1).to(g.dtype)
    elif var == "F2relu2":
        r = nl(site + ".relu", g, "relu", bos=True)
        a = r * r
    elif var.startswith("F2poly"):
        a = cheb_eval(self.he_coef.float(), self.he_lo, self.he_hi, g.float()).to(g.dtype)
        if CTX.bos_exact:
            a = torch.cat([F.silu(g[:, :1]), a[:, 1:]], 1)
    else:
        raise ValueError(var)
    return self.down_proj(a * u)


def norm_forward(self, x):
    dt = x.dtype
    xf = x.float()
    var, site = self.he_norm, f"norm.{self.he_name}"
    if not CTX.enabled or var == "N0":
        v = xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
        r = torch.rsqrt(v) if not CTX.enabled else nl(site + ".rsqrt", v, "rsqrt", bos=True)
        return self.weight * (xf * r).to(dt)
    if var.startswith("N1"):                                # DyT: gamma * tanh(alpha x) + beta
        y = nl(site + ".tanh", self.he_alpha.float() * xf, "tanh", bos=True)
        y = (self.weight.float() * y + self.he_beta.float())
    elif var.startswith("N2"):                              # frozen per-layer scale
        y = self.weight.float() * xf * self.he_scale
    else:
        raise ValueError(var)
    if var.endswith("bos"):   # position 0 is always BOS: its hidden state is public and deterministic -> exact norm
        y0 = self.weight.float() * xf[:, :1] * torch.rsqrt(xf[:, :1].pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        y = torch.cat([y0, y[:, 1:]], 1)
    return y.to(dt)


# ----------------------------------------------------------------------------------------------- arms
ARMS = {
    "base": {},
    "A1": dict(attn="A1"), "A2": dict(attn="A2"), "A3": dict(attn="A3"),
    "A4relu": dict(attn="A4"), "A4relu2": dict(attn="A4sq"), "A5": dict(attn="A5"), "A6": dict(attn="A6"),
    "A7w64f25": dict(attn="A7", window=64, frac=0.25), "A7w64f50": dict(attn="A7", window=64, frac=0.5),
    "A7w128f50": dict(attn="A7", window=128, frac=0.5), "A7w64f100": dict(attn="A7", window=64, frac=1.0),
    "F1": dict(ffn="F1"), "F2relu2": dict(ffn="F2relu2"), "F2poly2": dict(ffn="F2poly2"),
    "F2poly3": dict(ffn="F2poly3"),
    "F0clamp2": dict(ffn="F0clamp", clip_factor=2.0), "F0clamp1": dict(ffn="F0clamp", clip_factor=1.0),
    "N1": dict(norm="N1"), "N2": dict(norm="N2"), "N1bos": dict(norm="N1bos"), "N2bos": dict(norm="N2bos"),
    "A3_F1_N1bos": dict(attn="A3", ffn="F1", norm="N1bos"), "A6_F1_N1bos": dict(attn="A6", ffn="F1", norm="N1bos"),
    "A3_F1_N1": dict(attn="A3", ffn="F1", norm="N1"),
    "A3_F2poly3_N2": dict(attn="A3", ffn="F2poly3", norm="N2"),
    "A1_F2poly3_N2": dict(attn="A1", ffn="F2poly3", norm="N2"),
    "A6_F1_N1": dict(attn="A6", ffn="F1", norm="N1"),
    "A1_F1_N2": dict(attn="A1", ffn="F1", norm="N2"),
    "P3A1c10": dict(attn="A1", cap=10.0), "P3A1c20": dict(attn="A1", cap=20.0),
    "P3A2c10": dict(attn="A2", cap=10.0), "P3A2c20": dict(attn="A2", cap=20.0),
    "P3A0c20": dict(attn="A0", cap=20.0),
    **{f"P1k{k}": dict(attn="P1", nfixed=k) for k in (16, 32, 64, 128, 256)},
    # Cerium-aligned: per layer, whole groups (g2 = 2-head score tile, g4 = 4 query heads of one KV head)
    **{f"P1g{g}x{n}": dict(attn="P1", group=g, per_layer=n) for g, n in ((2, 2), (2, 4), (4, 4), (2, 8), (4, 8))},
    "A7w128f100": dict(attn="A7", window=128, frac=1.0),
    # cost lane's recommendation: soft-capped softmax_1 + window 128 (4 sinks) on half the 4-head groups per layer
    "P3A2c20_A7w128g4x16": dict(attn="A2", cap=20.0, window=128, win_group=4, win_per_layer=16),
    # fixed heads in 4-head groups, non-uniform quota (cheapest groups anywhere), 8 or 16 groups in total
    "P1g4t8": dict(attn="P1", fix_group=4, fix_total=8), "P1g4t16": dict(attn="P1", fix_group=4, fix_total=16),
    "P3A2c20_A7w128g4x16_P1g4t8": dict(attn="A2", cap=20.0, window=128, win_group=4, win_per_layer=16,
                                       fix_group=4, fix_total=8),
    "P3A2c20_A7w128g4x16_P1g4t16": dict(attn="A2", cap=20.0, window=128, win_group=4, win_per_layer=16,
                                        fix_group=4, fix_total=16),
    # the full stack (cost model's headline): no-max soft-capped softmax_1 + window 128 on half the KV groups
    # + range-regularized degree-8 sign-free SiLU on [-6, 6] with Cerium's signs kept in the last layer
    "P3A2c20_A7w128g4x16_F3R6d8L": dict(attn="A2", cap=20.0, window=128, win_group=4, win_per_layer=16,
                                        ffn="F3", R=6, deg=8, perchannel=False, last_signs=True),
    "A7w64g4x16": dict(attn="A7", window=64, group=4, per_layer=16),
    "A7w128g4x16": dict(attn="A7", window=128, group=4, per_layer=16),
    # range-regularized sign-free SiLU: Chebyshev degree d on public [-R, R], trainable (per-channel optional),
    # last layer optionally keeps Cerium's piecewise (sign) SiLU
    **{f"F3R{R}d{d}{'pc' if pc else ''}{'L' if last else ''}": dict(ffn="F3", R=R, deg=d, perchannel=pc, last_signs=last)
       for R in (4, 6, 8) for d in (7, 8) for pc in (False, True) for last in (False, True)},
    "F0anneal": dict(ffn="F0anneal"),
    "W714": dict(ffn="F0", prune=0.714),   # same encrypted cost as F1 on Cerium (ffn10240 / 14336)
    **{f"F3R{R}d{d}Lc": dict(ffn="F3", R=R, deg=d, perchannel=False, last_signs=True, clamp=True)
       for R in (6, 8) for d in (7, 8)},
    "F3R8d8c": dict(ffn="F3", R=8, deg=8, perchannel=False, last_signs=False, clamp=True),
    "F3softR6d8L": dict(ffn="F3", R=6, deg=8, perchannel=False, last_signs=True, soft=True),
    "F3R16d20L": dict(ffn="F3", R=16, deg=20, perchannel=False, last_signs=True),
    "P3A2c20_A7w128g4x16_F3soft": dict(attn="A2", cap=20.0, window=128, win_group=4, win_per_layer=16,
                                       ffn="F3", R=6, deg=8, perchannel=False, last_signs=True, soft=True),
    **{f"P3A2c20k{k}": dict(attn="A2", cap=20.0, k=float(k)) for k in (64, 256, 1024)},
    **{f"P3A2c{c}k{k}": dict(attn="A2", cap=float(c), k=float(k)) for c in (8, 12) for k in (64, 256, 1024)},
    "P3A2c12k256_cp7sp24": dict(attn="A2", cap=12.0, k=256.0, cap_poly_train="deg7", score_pen=24.0),
    "P3A2c12k256_A7w128g4x16_F3R16d20L_cp7sp24": dict(attn="A2", cap=12.0, k=256.0, cap_poly_train="deg7",
                                                      score_pen=24.0, window=128, win_group=4, win_per_layer=16,
                                                      ffn="F3", R=16, deg=20, perchannel=False, last_signs=True),
    "P3A2c12k256_A7w128g4x16_F3R16d20L_cp7sp24w4": dict(attn="A2", cap=12.0, k=256.0, cap_poly_train="deg7",
                                                        score_pen=24.0, score_pen_w=4.0, window=128, win_group=4,
                                                        win_per_layer=16, ffn="F3", R=16, deg=20, perchannel=False,
                                                        last_signs=True),
    **{f"P3A2c12k{k}_A7w128g4x16_F3R16d20L": dict(attn="A2", cap=12.0, k=float(k), window=128, win_group=4,
                                                    win_per_layer=16, ffn="F3", R=16, deg=20, perchannel=False,
                                                    last_signs=True) for k in (256, 1024)},
    **{f"P3A2c20k{k}_A7w128g4x16_F3R16d20L": dict(attn="A2", cap=20.0, k=float(k), window=128, win_group=4,
                                                    win_per_layer=16, ffn="F3", R=16, deg=20, perchannel=False,
                                                    last_signs=True) for k in (64, 256, 1024)},
    "P3A2c20_A7w128g4x16_F3soft_p12": dict(attn="A2", cap=20.0, window=128, win_group=4, win_per_layer=16,
                                           ffn="F3", R=6, deg=8, perchannel=False, last_signs=True, soft=True,
                                           pen_c=12.0),
    "P3A2c20_A7w128g4x16_F3R16d20L": dict(attn="A2", cap=20.0, window=128, win_group=4, win_per_layer=16,
                                          ffn="F3", R=16, deg=20, perchannel=False, last_signs=True),
    "P3A2c20_A7w128g4x16_F3R6d8Lc": dict(attn="A2", cap=20.0, window=128, win_group=4, win_per_layer=16,
                                         ffn="F3", R=6, deg=8, perchannel=False, last_signs=True, clamp=True),
}


def head_variability(ref_pattern):
    """Per (layer, head): mean over rows of sum_j Var(p_ij) across calibration sequences. Low = input-independent."""
    out = []
    for l in sorted(ref_pattern):
        s1, s2, n = ref_pattern[l]
        out.append(((s2 / n - (s1 / n) ** 2).clamp(min=0).sum(-1).mean(-1)).cpu())
    return torch.stack(out)  # layers, heads


def patch_classes():
    import transformers.models.llama.modeling_llama as ml
    ml.eager_attention_forward = he_attention
    ml.LlamaMLP.forward = mlp_forward
    ml.LlamaRMSNorm.forward = norm_forward


def norms_of(model):
    m = model.model
    out = [("final", m.norm)]
    for l, layer in enumerate(m.layers):
        out += [(f"L{l}.in", layer.input_layernorm), (f"L{l}.post", layer.post_attention_layernorm)]
    return out


def apply_arm(model, arm, ref):
    """Set per-module variant attributes. `ref` = summaries of the reference model's collect pass."""
    spec = ARMS[arm]
    attn, ffn, norm = spec.get("attn", "A0"), spec.get("ffn", "F0"), spec.get("norm", "N0")
    dev = model.device
    info = {}
    def pick(score, spec, k_global):
        """True = selected. Global lowest-k, or (spec group/per_layer) per layer the lowest-scoring aligned groups
        of `group` consecutive query heads (group 4 = one GQA KV group; group 2 = one Cerium score tile)."""
        if "total" in spec:   # non-uniform: the `total` cheapest aligned groups anywhere in the model
            g = spec["group"]
            Lh, Hh = score.shape
            gs = score.reshape(Lh, Hh // g, g).sum(-1)
            sel = torch.zeros(Lh * (Hh // g), dtype=torch.bool)
            sel[gs.flatten().argsort()[: spec["total"]]] = True
            return sel.reshape(Lh, Hh // g).repeat_interleave(g, dim=1)
        if "group" in spec:
            g, per = spec["group"], spec["per_layer"]
            Lh, Hh = score.shape
            gs = score.reshape(Lh, Hh // g, g).sum(-1)
            idx = gs.argsort(-1)[:, : per // g]
            sel = torch.zeros(Lh, Hh // g, dtype=torch.bool)
            sel.scatter_(1, idx, True)
            return sel.repeat_interleave(g, dim=1)
        thr = score.flatten().sort().values[k_global - 1] if k_global > 0 else -1
        return score <= thr
    if "window" in spec:   # A7, or a window added to another variant (win_group / win_per_layer)
        key = f"head_mass_outside_w{spec['window']}"
        masses = torch.stack([torch.tensor(ref[f"attn.L{l}.headmass"][key]) for l in range(len(model.model.layers))])
        wspec = dict(group=spec["win_group"], per_layer=spec["win_per_layer"]) if "win_group" in spec else spec
        local = pick(masses, wspec, int(round(spec.get("frac", 0) * masses.numel())))
        info["local_heads_per_layer"] = local.sum(1).tolist()
        info["mean_mass_outside_window_local"] = masses[local].mean().item()
    if attn == "P1" or "fix_group" in spec:   # fixed heads, alone or on top of another variant
        var_lh = head_variability(ref["_pattern"])
        fspec = dict(group=spec["fix_group"], total=spec["fix_total"]) if "fix_group" in spec else spec
        fixed = pick(var_lh, fspec, spec.get("nfixed", 0))
        info["fixed_heads_per_layer"] = fixed.sum(1).tolist()
        info["n_fixed"] = int(fixed.sum())
        info["fixed_heads"] = [[l, h] for l, h in fixed.nonzero().tolist()]
    for l, layer in enumerate(model.model.layers):
        a = layer.self_attn
        a.he_attn = attn
        H = model.config.num_attention_heads
        if attn == "A1":
            a.he_shift = nn.Parameter(torch.tensor(ref[f"attn.L{l}.score"]["head_max"], device=dev))
        if attn == "A5":
            c = -ref[f"attn.L{l}.score"]["p0.1"]
            a.he_c = nn.Parameter(torch.full((H,), c, device=dev))
        if "window" in spec:
            a.he_window, a.he_sinks, a.he_local = spec["window"], 4, local[l]
        a.he_cap = spec.get("cap")
        a.he_cap_poly_train = spec.get("cap_poly_train")
        a.he_score_pen = spec.get("score_pen")
        a.he_score_pen_w = spec.get("score_pen_w", 1.0)   # weight relative to --range-pen
        a.he_k = spec.get("k", 1.0)
        if attn == "A1" and a.he_cap:
            a.he_shift.data = a.he_cap * torch.tanh(a.he_shift.data / a.he_cap)
        if attn == "P1" or "fix_group" in spec:
            s1, _, n = ref["_pattern"][l]
            a.he_fixed = fixed[l].to(dev)
            a.he_P = (s1 / n).to(dev)
        mlp = layer.mlp
        mlp.he_ffn, mlp.he_layer = ffn, l
        if "prune" in spec:   # structured FFN width pruning: keep the channels with the largest mean |silu(g) u|
            score = torch.tensor(ref[f"ffn.L{l}.silu"]["ch_glu_abs_mean"])
            keep = int(round(spec["prune"] * score.numel()))
            idx = score.topk(keep).indices.sort().values.to(dev)
            for name_, dim in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
                old = getattr(mlp, name_)
                w = old.weight.data.index_select(dim, idx).clone()
                new = nn.Linear(w.shape[1], w.shape[0], bias=False, device=dev, dtype=w.dtype)
                new.weight.data.copy_(w)
                setattr(mlp, name_, new)
            if l == 0:
                info["ffn_width"] = [score.numel(), keep]
        if ref is not None:   # public clip / penalty bound from the reference calibration
            st = ref[f"ffn.L{l}.silu"]
            mlp.he_clip_c = spec.get("clip_factor", 2.0) * max(abs(st["p0.1"]), abs(st["p99.9"]))
        if ffn == "F3":
            R, d = float(spec["R"]), spec["deg"]
            coef, err = cheb_fit("silu", -R, R, d)
            c = torch.tensor(coef, device=dev)
            if spec["perchannel"]:
                c = c[None].repeat(mlp.gate_proj.out_features, 1)
            mlp.he_coef = nn.Parameter(c)
            mlp.he_R, mlp.he_clip_c = R, R
            mlp.he_f3_clamp = bool(spec.get("clamp", False))
            mlp.he_f3_soft = bool(spec.get("soft", False))
            if mlp.he_f3_soft:   # the public input range is [-16, 16]; the penalty keeps the gate inside it
                mlp.he_in_range = mlp.he_clip_c = 16.0
            if "pen_c" in spec:  # penalty threshold below the input range: headroom before the clamp's edge
                mlp.he_clip_c = float(spec["pen_c"])
            mlp.he_last_signs = bool(spec["last_signs"]) and l == len(model.model.layers) - 1
            if l == 0:
                info["f3_fit_max_abs_err_on_R"] = err["max_abs_err_on_range"]
        if hasattr(mlp, "he_clip_c"):
            info.setdefault("clip_c", []).append(mlp.he_clip_c)
        if ffn.startswith("F2poly"):
            st = ref[f"ffn.L{l}.silu"]
            w = st["max"] - st["min"]
            lo, hi = st["min"] - 0.05 * w, st["max"] + 0.05 * w
            coef, err = cheb_fit("silu", lo, hi, int(ffn[-1]))
            err = err["max_abs_err_on_range"]
            mlp.he_coef = nn.Parameter(torch.tensor(coef, device=dev))
            mlp.he_lo, mlp.he_hi = lo, hi
            info.setdefault("silu_fit", []).append(dict(layer=l, lo=lo, hi=hi, degree=int(ffn[-1]), max_abs_err=err))
    for name, nm in norms_of(model):
        nm.he_norm, nm.he_name = norm, name
        if norm != "N0":
            med_rms = math.sqrt(ref[f"norm.{name}.rsqrt"]["p50"])
            if norm.startswith("N1"):
                nm.he_alpha = nn.Parameter(torch.tensor(1 / med_rms, device=dev))
                nm.he_beta = nn.Parameter(torch.zeros(nm.weight.shape, device=dev))
            else:
                nm.he_scale = 1 / med_rms
            info.setdefault("median_rms", {})[name] = med_rms
    return dict(attn=attn, ffn=ffn, norm=norm, **{k: v for k, v in spec.items() if k not in ("attn", "ffn", "norm")}), info


# ----------------------------------------------------------------------------------------------- data / eval / train
def load_tokens(tok, data_dir, split):
    from datasets import load_from_disk
    ds = load_from_disk(data_dir)[split]
    return torch.tensor(tok("\n\n".join(ds["text"]), add_special_tokens=False)["input_ids"])


def eval_seqs(ids, L, nseq, bos):
    n_chunks = len(ids) // (L - 1)
    starts = np.linspace(0, n_chunks - 1, nseq).astype(int) * (L - 1)
    return torch.stack([torch.cat([torch.tensor([bos]), ids[s:s + L - 1]]) for s in starts])


def random_windows(ids, L, n, bos, gen):
    starts = torch.randint(0, len(ids) - L, (n,), generator=gen)
    return torch.stack([torch.cat([torch.tensor([bos]), ids[s:s + L - 1]]) for s in starts.tolist()])


@torch.no_grad()
def ppl(model, seqs, bs):
    model.eval()
    nll, cnt = 0.0, 0
    for i in range(0, len(seqs), bs):
        x = seqs[i:i + bs].to(model.device)
        logits = model(input_ids=x, use_cache=False).logits.float()
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum")
        nll += loss.item()
        cnt += x[:, 1:].numel()
    v = math.exp(nll / cnt) if nll / cnt < 700 else math.inf
    return v if math.isfinite(v) else float("inf")


@torch.no_grad()
def collect(model, calib, bs=4, headmass=False):
    CTX.mode, CTX.stats, CTX.fits, CTX.oor, CTX.headmass = "collect", {}, {}, {}, headmass
    model.eval()
    for i in range(0, len(calib), bs):
        model(input_ids=calib[i:i + bs].to(model.device), use_cache=False)
    CTX.mode, CTX.headmass = "exact", False
    return {s: summarize(s) for s in CTX.stats}


def wrap_lora(model, r=16):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0,
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                            "gate_proj", "up_proj", "down_proj"]))


def load_ft_state(model, path):
    """Re-create a fine-tuned arm from its saved deltas (<arm>.ft_state.pt: LoRA + variant params)."""
    pm = wrap_lora(model)
    sd = torch.load(path, map_location="cpu")
    params = dict(pm.named_parameters())
    for n_, v in sd.items():
        params[n_].data = v.to(params[n_].device, dtype=params[n_].dtype if "lora_" not in n_ else v.dtype)
    pm.eval()
    return pm, len(sd)


def train(model, train_ids, cfg, bos, log, eval_fn=None):
    """LoRA on all linears + full training of the variant's own params (he_*) and, for norm arms, norm weights.
    Loss = CE + KL(teacher || student); teacher = the same weights with patches and adapters off."""
    from peft import LoraConfig, get_peft_model
    import copy
    teacher = copy.deepcopy(model).eval() if cfg.get("train_mlp") else None
    if teacher is not None:
        for p in teacher.parameters():
            p.requires_grad_(False)
    pm = wrap_lora(model, cfg["lora_r"])
    lora, scal, normw, mlpw = [], [], [], []
    for n_, p in pm.named_parameters():
        if "lora_" in n_:
            lora.append(p)
        elif ".he_" in n_:
            p.requires_grad_(True); scal.append(p)
        elif cfg["train_norm"] and "norm" in n_ and n_.endswith("weight"):
            p.requires_grad_(True); normw.append(p)
        elif cfg.get("train_mlp") and ".mlp." in n_ and "base_layer.weight" in n_:
            p.requires_grad_(True); mlpw.append(p)
    groups = [dict(params=lora, lr=cfg["lr"])]
    if mlpw: groups.append(dict(params=mlpw, lr=cfg["lr_mlp"]))
    if scal: groups.append(dict(params=[p for p in scal], lr=cfg["lr_scalar"]))
    if normw: groups.append(dict(params=normw, lr=cfg["lr_norm"]))
    for g in groups:   # fp32 master copies for trainable params
        for p in g["params"]:
            p.data = p.data.float()
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    steps, warm = cfg["steps"], max(cfg["steps"] // 30, 1)
    base_lrs = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator().manual_seed(cfg["seed"])
    t0 = time.time()
    curve, checkpoints = [], {}
    eval_at = set(cfg.get("eval_at", []))
    anneal_steps = int(cfg.get("anneal_frac", 0) * steps)
    pm.train()
    for step in range(steps):
        if anneal_steps:
            CTX.anneal = min(1.0, step / anneal_steps)
        f = min(1, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * f
        x = random_windows(train_ids, cfg["seq_len"], cfg["batch"], bos, gen).to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            CTX.pen = 0.0 if cfg.get("range_pen", 0) > 0 else None
            bd = cfg.get("block_distill", 0) > 0
            out = pm(input_ids=x, use_cache=False, output_hidden_states=bd)
            logits = out.logits[:, :-1].float()
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
            loss = ce
            if CTX.pen is not None:
                loss = loss + cfg["range_pen"] * CTX.pen
                pen_val = float(CTX.pen)
                CTX.pen = None
            if cfg["distill"] > 0:
                with torch.no_grad():
                    CTX.enabled, mode = False, CTX.mode
                    CTX.mode = "exact"
                    if teacher is not None:
                        tout = teacher(input_ids=x, use_cache=False, output_hidden_states=bd)
                    else:
                        with pm.disable_adapter():
                            tout = pm(input_ids=x, use_cache=False, output_hidden_states=bd)
                    t = tout.logits[:, :-1].float()
                    CTX.enabled, CTX.mode = True, mode
                kl = F.kl_div(F.log_softmax(logits, -1), F.log_softmax(t, -1), log_target=True, reduction="batchmean") / x.size(1)
                loss = ce + cfg["distill"] * kl
                if bd:   # per-block hidden-state distillation (normalized MSE, BOS excluded)
                    hs, ht = out.hidden_states[1:], tout.hidden_states[1:]
                    blk = sum(F.mse_loss(a_[:, 1:].float(), b_[:, 1:].float()) / b_[:, 1:].float().pow(2).mean()
                              for a_, b_ in zip(hs, ht)) / len(hs)
                    loss = loss + cfg["block_distill"] * blk
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            curve.append(dict(step=step, loss=round(loss.item(), 4), ce=round(ce.item(), 4)))
        if eval_fn is not None and (step + 1) in eval_at:
            lam = CTX.anneal
            CTX.anneal = 1.0 if anneal_steps else lam
            master = [p.data for p in mlpw]          # fully trained MLP weights are fp32 masters: eval in bf16
            for p in mlpw:
                p.data = p.data.to(torch.bfloat16)
            checkpoints[step + 1] = dict(eval_fn(pm), anneal=lam)
            for p, m_ in zip(mlpw, master):
                p.data = m_
            log(f"checkpoint {step + 1}: {checkpoints[step + 1]}")
            CTX.anneal = lam
            pm.train()
        if step % 50 == 0 or step == steps - 1:
            log(f"step {step} loss {loss.item():.4f} ce {ce.item():.4f}"
                + (f" pen {pen_val:.4f}" if cfg.get("range_pen", 0) > 0 else "") + f" {time.time()-t0:.0f}s")
        if not math.isfinite(loss.item()):
            log("non-finite loss, stopping"); return pm, dict(stopped_at=step, nonfinite=True, seconds=time.time() - t0)
    pm.eval()
    for p in mlpw:                               # back to the model's dtype for the final evals
        p.data = p.data.to(torch.bfloat16)
    del teacher
    CTX.anneal = 1.0
    return pm, dict(steps=steps, seconds=time.time() - t0, final_ce=ce.item(), curve=curve, checkpoints=checkpoints)

"""Cerium constant scales from scale_tracker.py: check them on the baseline softmax, solve them for the repack.

  python scale_solve.py baseline <twin_ref.pkl> <out_dir>
      1. check: the runner's own constants (get_softmax_inputs) in the tracked baseline softmax_128x128_vec,
         inputs = the twin's packed QK scores of call 0; every add must see equal scales, every OutScale label
         is compared with the tracked scale, and the decrypted-value simulation is compared with the twin.
      2. solve: the same function with the runner's softmax constants treated as unknown (all but the max's
         sign polynomials and the 1/sqrt, which the repack does not use), Cerium's divisors and one anchor
         (exp's output at Primes[11] Primes[10], as get_exp_inputs_bootstrap picks it); each solved scale is
         compared with the runner's.
  python scale_solve.py repack <twin_ref.pkl> <out_dir>
      hooks/softmax_repack_scaled.py: solve every rp_* constant, pick each bootstrap's divisor from the values
      that reach it, then simulate the function on the twin's QK scores of all 8 calls and compare with the
      plaintext P3A2c20 softmax. Writes <out_dir>/constants.json ({name: (value, scale)}, read by
      with_constants.py) and repack.json.
  python scale_solve.py silu <twin_ref.pkl> <out_dir>
      the same for hooks/silu_f3soft_scaled.py (the stack's SiLU): inputs = the twin's 28 (v, w) pairs of the
      FFN, compared with the exact soft-clamp + polynomial times w. Writes constants.json and silu.json.
Run inside the Cerium image with PYTHONPATH as in stage.sh (the patched checkout + compiled DSL).
"""
import ast
import json
import math
import os
import pickle
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
mode, twin_path, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
team = Path(os.environ.get("TEAM_COPY", "work/cerium"))
llama = team / "benchmarks/llama"
sys.path.insert(0, str(llama))
sys.path.insert(0, str(here))
os.environ.setdefault("LLAMA_FFN_DIM", "14336")

from cerium.compiler._cerium_compiler import Function  # noqa: E402
from primes import Primes  # noqa: E402
from scale_tracker import SLOTS, FactorBelowOne, Tracker  # noqa: E402

P = Primes
twin = pickle.load(open(twin_path, "rb"))


def runner_functions(*names):
    """The runner's get_*_inputs, executed from its source (the runner itself needs the GPU runtime)."""
    tree = ast.parse((llama / "llama_runner.py").read_text())
    ns = {"np": np, "math": math, "Primes": P, "SLOTS": SLOTS}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("get_"):
            exec(compile(ast.Module([node], []), "llama_runner.py", "exec"), ns)
    return [ns[n] for n in names]


get_softmax_inputs, get_qk_inputs, get_sign_inputs = runner_functions(
    "get_softmax_inputs", "get_matmul_ct128x128_ct128x128_transpose_inputs", "get_sign_inputs")
soft_in, soft_scales = get_softmax_inputs()
qk_in, qk_scales = get_qk_inputs()
runner = {**soft_in, **qk_in}
labels = {**soft_scales, **qk_scales}
QK_SCALE = P[15] * P[14] / 8          # attention_QK_bs: the transpose matmul's output (mask_re at P15 P14 / 8)
MASK_SCALE = P[8] * P[7]              # sample_inputs["att_mask"]
SOFTMAX_LABEL = labels["attention_softmax0"]
Q_GROUND = P[0] * P[1]

import llama_cerium as LC  # noqa: E402

LC.LVL = 52
LC.configureBootstrapLVL(52)


CURRENT = [None]


def build(tracker_kw, define, fn="softmax_128x128_vec"):
    """Build the bootstrap functions (untracked) and one function (tracked) in a fresh program."""
    LC.LlamaPlaintextInputs.clear()
    LC.LlamaCiphertextInputs.clear()
    fn = fn.replace("_function", "")
    T = Tracker(Function, P, tracked=lambda name: name.startswith(fn), **tracker_kw)
    CURRENT[0] = T
    LC.TestFunctionOutputVec2 = lambda name, x: T.mark(name, x)
    with LC.CeriumProgram("scales", rns_bit_size=LC.SCALE, num_gpus=1):
        LC.bootstrap_32K_35lvl_t1_vec_function()
        LC.bootstrap_32K_33lvl_t1_vec_function()
        define()
    T.close()
    kept = {id(b["in"]) for b in T.boots} | {id(n) for n in T.outputs.values()} | {id(n) for n in T.marks.values()}
    for n in T.nodes.values():      # only bootstrap inputs, outputs and marks keep their slot vectors
        if id(n) not in kept:
            n.m = None
    T.keep.clear()
    return T


def decode(node, scale):
    return node.m / scale


def cmp(u, w, where):
    u, w = np.asarray(u, float)[where], np.asarray(w, float)[where]
    return {"cos": float(u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-300)),
            "max_rel": float(np.abs(u - w).max() / (np.abs(w).max() + 1e-300)),
            "max_abs_err": float(np.abs(u - w).max())}


def carried(z):
    return z.real if np.abs(z.real).max() >= np.abs(z.imag).max() else z.imag


def boot_report(T):
    rows = []
    for i, b in enumerate(T.boots):
        s = T.scale_of(b["in"].lin)
        v = np.abs(b["in"].m).max() / s if b["in"].m is not None else None
        rows.append({"site": i, "sf": b["sf"], "level_in": b["level"], "log2_scale_in": math.log2(s),
                     "max_abs_value": v, "max_message_over_q0": None if v is None else v * s / Q_GROUND})
    return rows


report = {}
mask = np.asarray(twin["att_mask"], float)
live = mask > 0

if mode not in ("baseline", "repack", "silu", "fault"):
    raise SystemExit(f"unknown mode {mode}")
if mode == "baseline":
    # ---------------------------------------------------------------- 1. check with the runner's constants
    known = {k: v[1] for k, v in runner.items()}
    known.update(A0=QK_SCALE, A1=QK_SCALE, att_mask=MASK_SCALE)
    values = {k: v[0] for k, v in runner.items()}
    cts = {"A0": np.asarray(twin["attention_QK0"]), "A1": 1j * np.asarray(twin["attention_QK1"]), "att_mask": mask}
    T = build(dict(known=known, values=values, ct_inputs=cts), lambda: LC.softmax_128x128_vec_function("_check"))
    _, _, bad = T.solve()
    report["check_add_mismatches"] = [{"where": c, "ratio": r} for c, r in bad]
    marks = {}
    for name, node in T.marks.items():
        lab = labels.get(f"attention_0_{name}0")
        tracked = T.scale_of(node.lin)
        marks[name] = {"tracked": tracked, "label": lab, "label_over_tracked": None if lab is None else lab / tracked}
    for k in (0, 1):
        node = T.outputs[f"s{k}"]
        tracked = T.scale_of(node.lin)
        marks[f"s{k} (attention_softmax{k})"] = {"tracked": tracked, "label": SOFTMAX_LABEL,
                                                 "label_over_tracked": SOFTMAX_LABEL / tracked}
        dec = carried(decode(node, SOFTMAX_LABEL)[0])
        report[f"value_s{k}_vs_twin_softmax"] = cmp(dec, twin[f"attention_softmax{k}"], live)
    for name in ("exp", "softmax_sum", "inverse"):
        for k in (0, 1):
            dec = carried(decode(T.marks[name], labels[f"attention_0_{name}{k}"])[k])
            report[f"value_{name}{k}_vs_twin"] = cmp(dec, twin[f"attention_0_{name}{k}"], live if name == "exp" else
                                                     np.arange(SLOTS) % 128 == 127)
    report["check_scales"] = marks
    report["check_bootstraps"] = boot_report(T)
    report["check_worst_modulus_log2_margin"] = T.worst_modulus

    # ---------------------------------------------------------------- 2. solve the same constants
    skip = ("max_g3_", "max_f3_", "softmax_isqrt_")
    free = {k for k in soft_in if not k.startswith(skip) and k != "max_epsilon"} | {"QK_bs_scale_factor"}
    known2 = {k: v for k, v in known.items() if k not in free}
    divs = {"QK_bs_scale_factor": 8, "array_max_bootstrap_scale_factor": 1 << 12, "exp_bootstrap_sf": 1 << 14,
            "softmax_sum_sf": 1 << 13}

    # The max's sign polynomials carry Cerium's deliberate value scalings (x1.1, /1.05) and its output is a label:
    # keep that sub-circuit as the runner wrote it (no constraints inside) and restart the bookkeeping at its
    # output, at the runner's sign_output_scale, as get_softmax_inputs does.
    sign_out = get_sign_inputs(P[15] * P[14] / P[15], 15, 1 << 12, "max", bootstrapAfter=False)[1]
    known2["QK_bs_scale_factor"] = runner["QK_bs_scale_factor"][1]   # pinned by the sign's known coefficients
    free.discard("QK_bs_scale_factor")
    sign = LC.sign_new_short

    def define():
        def relabeled(x, prefix, bootstrapAfter=True):
            CURRENT[0].quiet = True
            y = sign(x, prefix, bootstrapAfter)
            CURRENT[0].quiet = False
            CURRENT[0].relabel(y, sign_out)
            return y
        LC.sign_new_short = relabeled
        try:
            LC.softmax_128x128_vec_function("_solve")
        finally:
            LC.sign_new_short = sign
    T2 = build(dict(known=known2, free=free, divs=divs, sf_rule="cerium"), define)
    exp_node = T2.marks["exp"]
    T2.soft.append((0, exp_node.lin.shift(-math.log(P[11] * P[10])), "exp output = P11 P10 (Cerium's pick)"))
    sol, taken, bad2 = T2.solve()
    used = {n for lin, _ in T2.rows for n in lin.t} | {n for _, lin, _ in T2.soft for n in lin.t} | set(T2.derived)
    solved = {}
    for k in sorted(free):
        if k not in used:
            continue
        mine, theirs = math.exp(sol[k]), runner[k][1]
        solved[k] = {"solved": mine, "runner": theirs, "runner_over_solved": theirs / mine}
    report["solve"] = solved
    report["solve_soft_rows_taken"] = taken
    report["solve_hard_residuals"] = [{"where": c, "ratio": r} for c, r in bad2]
    report["solve_unused_free"] = sorted(free - used)


def solve_hook(hook_file, prefix, fn_name, known_base, outputs, out_label, calls, fixed_values):
    """Solve every <prefix>_* constant of a hook's function (all but the [1, i] factors <prefix>_j*, at scale 1),
    with every function output at out_label; pick each bootstrap's divisor from the values of `calls` (a list of
    ct_inputs, one per simulated call); simulate each call. -> (hook, constants, per-call trackers, report)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("hook_" + prefix, here / "hooks" / hook_file)
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    hook.install(LC)
    j = prefix + "_j"

    class Free:
        def __contains__(self, n):
            return n.startswith(prefix + "_") and not n.startswith(j)

        def __bool__(self):
            return True

    class Known(dict):
        def __contains__(self, n):
            return n.startswith(j) or dict.__contains__(self, n)

        def __getitem__(self, n):
            return 1.0 if n.startswith(j) else dict.__getitem__(self, n)

    class Divs(dict):    # first pass: every bootstrap divisor 2^10; then each from the values that reach it
        def __contains__(self, n):
            return n.startswith(prefix + "_") and n.endswith("_sf")

        def __missing__(self, n):
            return 1024.0

    known, free, divs = Known(known_base), Free(), Divs()
    sf_values = getattr(hook, "SF_VALUES", {})

    def define():
        getattr(LC, fn_name)()

    def solve_and_simulate():
        while True:
            T = build(dict(known=known, free=free, divs=divs, sf_values=sf_values), define, fn_name)
            for o in outputs:
                T.target(T.outputs[o], out_label, f"output {o} at the label the next function expects")
            try:
                sol, taken, bad = T.solve()
                break
            except FactorBelowOne as low:       # the next segment starts lower: lower this input too
                divs[low.sf] = divs[low.sf] * 2.0 ** math.ceil(-math.log2(low.d))
                print(f"{low}: divisor of {low.sf} -> 2^{math.log2(divs[low.sf]):.0f}", flush=True)
        if bad:
            raise SystemExit(f"inconsistent: {bad[:5]}")
        values = {**hook.constant_values(), **fixed_values}
        sims = [build(dict(known=known, free=free, sol=sol, values=values, ct_inputs=c, divs=divs, sf_values=sf_values),
                      define, fn_name)
                for c in calls]
        return sol, taken, T, sims, values

    sol, taken, T, sims, values = solve_and_simulate()
    bumped = {k for k, d in divs.items() if d != 1024.0}
    # each bootstrap's divisor: largest message / q0 at 2^BOOT_LOG2_RATIO (Cerium's own sites: 2^-14 .. 2^-5.3)
    target = 2.0 ** float(os.environ.get("BOOT_LOG2_RATIO", "-7"))
    for i, b in enumerate(sims[0].boots):
        if b["sf"] is None:
            continue
        v = max(np.abs(S.boots[i]["in"].m).max() / S.scale_of(S.boots[i]["in"].lin) for S in sims)
        lvl = sims[0].first_use[b["sf"]][1]
        canon = P[lvl - 1] * P[lvl - 2]
        divs[b["sf"]] = max(divs[b["sf"]] if b["sf"] in bumped else 1.0,
                            2.0 ** math.ceil(math.log2(max(v, 1e-30) * canon / (target * Q_GROUND))))
    sol, taken, T, sims, values = solve_and_simulate()
    rep = {"bootstraps": boot_report(sims[0]),
           "bootstrap_max_message_over_q0_all_calls": max(r["max_message_over_q0"] for S in sims for r in boot_report(S)),
           "worst_modulus_log2_margin": max(S.worst_modulus for S in sims),
           "log2_divisors": {k: math.log2(v) for k, v in sorted(divs.items())},
           "integer_factors": T.factors, "soft_rows_taken": taken}
    names = sorted(sims[0].created)
    consts = {k: (values[k], math.exp(sol[k]) if k in sol else known[k]) for k in names}
    rep["constants"] = {k: [str(np.asarray(v).ravel()[:1][0]) if not np.isscalar(v) else v, s]
                        for k, (v, s) in consts.items()}
    # Cerium encodes round(value x scale) in 64 bits: P3A2c12k256 (rp_keep at 2^70.2) decrypted garbage on the GPU
    enc = {k: math.log2(float(np.abs(np.asarray(v)).max()) * s) for k, (v, s) in consts.items() if np.abs(np.asarray(v)).max() > 0}
    rep["max_log2_encoded"] = max(enc.values())
    if rep["max_log2_encoded"] > 62:
        raise SystemExit(f"constants too large to encode (log2 |value| x scale > 62): "
                         f"{sorted(((round(e, 1), k) for k, e in enc.items() if e > 62), reverse=True)}")
    return hook, consts, sims, rep


if mode in ("repack", "fault"):
    cts = {f"A{k}": (1j if k % 2 else 1) * np.asarray(twin[f"attention_QK{k}"]) for k in range(16)}
    cts["att_mask"] = mask
    hook, consts, sims, rep = solve_hook(
        "softmax_repack_scaled.py", "rp", "softmax_128x128_vec_function",
        dict(QK_bs_scale_factor=runner["QK_bs_scale_factor"][1], att_mask=MASK_SCALE,
             **{f"A{k}": QK_SCALE for k in range(16)}),
        [f"s{k}" for k in range(16)], SOFTMAX_LABEL, [cts],
        {"QK_bs_scale_factor": runner["QK_bs_scale_factor"][0]})
    report.update(rep)
    report["recip"] = {"method": hook.RECIP, "iters": hook.ITERS, "hi": hook.HI,
                       "bootstraps_in_function": len(sims[0].boots)}
    if getattr(hook, "DUMPS", None):
        (out / "stages.json").write_text(json.dumps(hook.DUMPS))
    T2 = sims[0]
    coeffs, shift = hook.SOFTCAP_COEFFS, hook.SHIFT

    def reference(A, exact=False):
        """plaintext P3A2c20 softmax from the same scores, slot by slot (rows = 128-slot windows)"""
        A = np.asarray(A, float)
        if exact:
            e = np.exp(hook.CAP * np.tanh(80 * A / hook.CAP) - shift)
        else:
            e = (1 + (80 * sum(c * A ** i for i, c in enumerate(coeffs)) - shift) / 128) ** 128
        e = e * mask
        s = e.reshape(-1, 128).sum(1, keepdims=True) + hook.PLUS_K * math.exp(-shift)
        return (e.reshape(-1, 128) / s).ravel()

    if mode == "fault":
        # Re-simulate with the solved constants and one fault each; save the decoded 16 outputs per fault.
        base_known = {k: s_ for k, (v, s_) in consts.items()}
        base_known.update(att_mask=MASK_SCALE, **{f"A{k}": QK_SCALE for k in range(16)})
        base_vals = {k: v for k, (v, s_) in consts.items()}
        js = [k for k in consts if k.startswith("rp_j") and k.endswith("_im")]
        faults = {"none": ({}, 0.0), "i_as_0": ({k: [0j] for k in js}, 0.0), "i_as_1": ({k: [1.0] for k in js}, 0.0),
                  "i_as_minus_i": ({k: [-1j] for k in js}, 0.0)}
        for b in (16, 20, 24, 28):
            faults[f"boot_noise_2^{b}"] = ({}, 2.0 ** b)
        faults["evalmod_sine"] = ({}, "sine")
        for b in tuple(int(x) for x in os.environ.get("FAULT_NOISE_LOG2", "16,20,24,28,29,30").split(",")):
            faults[f"evalmod_sine+noise_2^{b}"] = ({}, ("sine", 2.0 ** b))
        for a in tuple(int(x) for x in os.environ.get("FAULT_REL_LOG2", "").split(",") if x):
            faults[f"evalmod_sine+relnoise_2^-{a}"] = ({}, ("sine", 0.0, 2.0 ** -a))
        dump = {}
        for name, (over, noise) in faults.items():
            sine = noise == "sine" or isinstance(noise, tuple)
            rel = noise[2] if isinstance(noise, tuple) and len(noise) > 2 else 0.0
            noise = noise[1] if isinstance(noise, tuple) else (0.0 if noise == "sine" else noise)
            S = build(dict(known=base_known, values={**base_vals, **over}, ct_inputs=cts, boot_noise=noise,
                           evalmod_sine=sine, boot_noise_rel=rel),
                      lambda: LC.softmax_128x128_vec_function(), "softmax_128x128_vec_function")
            dec = np.array([carried(decode(S.outputs[f"s{k}"], SOFTMAX_LABEL)[0]) for k in range(16)])
            dump[name] = dec
            report[name] = min(cmp(dec[k], reference(twin[f"attention_QK{k}"]), live)["cos"] for k in range(16))
            print(name, report[name], flush=True)
            if name == "evalmod_sine":
                print("  sine rel err per site:", [(b["sf"], round(b.get("sine_rel_err", -1), 6),
                                                    round(float(np.abs(b["in"].m).max() / Q_GROUND), 4)) for b in S.boots])
        np.savez(out / "fault_softmax.npz", **dump)
    res = {}
    for k in range(16):
        dec = carried(decode(T2.outputs[f"s{k}"], SOFTMAX_LABEL)[0])
        res[f"s{k}"] = {"vs_twin_of_dsl": cmp(dec, reference(twin[f"attention_QK{k}"]), live),
                        "vs_exact_P3A2c20": cmp(dec, reference(twin[f"attention_QK{k}"], exact=True), live)}
    report["outputs"] = res
    report["summary"] = {"min_cos_vs_dsl_twin": min(r["vs_twin_of_dsl"]["cos"] for r in res.values()),
                         "max_rel_vs_dsl_twin": max(r["vs_twin_of_dsl"]["max_rel"] for r in res.values()),
                         "min_cos_vs_exact": min(r["vs_exact_P3A2c20"]["cos"] for r in res.values())}

elif mode == "silu":
    # Cerium's FFN: v (gate) leaves its matmul at P20 P19 / 1000 (bootstrapped by silu with silu_vRF1 = (1, 1000)),
    # w (up) at P7 P6 (get_ffn_inputs); silu's output label is get_silu_inputs' ResScale (value act(v) w).
    get_silu_inputs, = runner_functions("get_silu_inputs")
    silu_label = get_silu_inputs(P[20] * P[19], 21, P[7] * P[6], 8)[1]
    V_SCALE, W_SCALE = P[20] * P[19] / 1000, P[7] * P[6]
    calls = [{"v0": np.asarray(twin[f"ffn_V{2 * j}"]), "v1": 1j * np.asarray(twin[f"ffn_V{2 * j + 1}"]),
              "w0": np.asarray(twin[f"ffn_W{2 * j}"]), "w1": np.asarray(twin[f"ffn_W{2 * j + 1}"])} for j in range(28)]
    hook, consts, sims, rep = solve_hook(
        os.environ.get("SILU_HOOK", "silu_f3soft_scaled.py"), "rs", "silu_function", dict(v0=V_SCALE, v1=V_SCALE, w0=W_SCALE, w1=W_SCALE),
        ["res0", "res1"], silu_label, calls, {})
    report.update(rep)
    worst = []
    for j, S in enumerate(sims):
        for k in (0, 1):
            dec = carried(decode(S.outputs[f"res{k}"], silu_label)[0])
            v, w = np.asarray(twin[f"ffn_V{2 * j + k}"]), np.asarray(twin[f"ffn_W{2 * j + k}"])
            worst.append(cmp(dec, hook.act(v) * w, np.abs(w) > 0))
    report["summary"] = {"min_cos_vs_exact_poly": min(c["cos"] for c in worst),
                         "max_rel_vs_exact_poly": max(c["max_rel"] for c in worst),
                         "act_fit_max_abs_err_on_16": float(np.abs(hook.act(np.linspace(-16, 16, 4001))
                                                                    - (lambda g: g / (1 + np.exp(-g)))(np.linspace(-16, 16, 4001))).max()),
                         "twin_VW_vs_silu_V_times_W": cmp(np.asarray(twin["ffn_VW0"]),
                                                         np.asarray(twin["ffn_V0"]) / (1 + np.exp(-np.asarray(twin["ffn_V0"])))
                                                         * np.asarray(twin["ffn_W0"]), np.abs(np.asarray(twin["ffn_W0"])) > 0)}
else:
    consts = None
if mode in ("repack", "silu", "fault"):
    sys.path.insert(0, str(Path(__file__).parent))
    import constants_json
    constants_json.save(consts, out / "constants.json")


(out / f"{mode}.json").write_text(json.dumps(report, indent=1, default=str))
print(json.dumps({k: v for k, v in report.items() if k not in ("constants", "outputs")}, indent=1, default=str)[:20000])

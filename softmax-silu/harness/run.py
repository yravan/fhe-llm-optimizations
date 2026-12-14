"""Run arms of the harness. One JSON per arm in <out>/<trial>/<arm>.json (never overwritten), ranges next to it.

  python run.py --trial q1 --mode quick --arms all
  python run.py --trial ft1 --mode ft --arms base,A3,F1 --steps 800
"""
import argparse, json, math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H

p = argparse.ArgumentParser()
p.add_argument("--trial", required=True)
p.add_argument("--mode", choices=["quick", "ft", "evalft", "scores"], required=True)
p.add_argument("--ft-from", default=None, help="evalft: trial whose <arm>.ft_state.pt deltas are loaded (no training)")
p.add_argument("--arms", default="all")
p.add_argument("--model", default="unsloth/Llama-3.2-1B")
p.add_argument("--data", default=os.path.expanduser("~/he-harness/wikitext2"))
p.add_argument("--out", default=os.path.expanduser("~/he-harness/results"))
p.add_argument("--nseq", type=int, default=64)
p.add_argument("--ncalib", type=int, default=16)
p.add_argument("--he", choices=["on", "off"], default="on")
p.add_argument("--poly-degree", type=int, default=8)
p.add_argument("--exp-r-max", type=int, default=8)
p.add_argument("--steps", type=int, default=800)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--distill", type=float, default=1.0)
p.add_argument("--device", default="cuda")
p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16", help="model weights (fp32 for CPU runs)")
p.add_argument("--bos-exact", type=int, default=1)
p.add_argument("--recip-iters-max", type=int, default=16)
p.add_argument("--silu-mode", choices=["poly", "piecewise", "perchannel"], default="poly")
p.add_argument("--silu-c-factor", type=float, default=2.0)
p.add_argument("--sigmoid-fit", choices=["uniform", "relative"], default="uniform")
p.add_argument("--sigmoid-floor", type=float, default=1e-4)
p.add_argument("--sweep-kind", default=None, help="after HE: re-run HE with only this kind replaced, at each --sweep-degrees")
p.add_argument("--sweep-degrees", default="4,6,8,12,16,24,32")
p.add_argument("--sweep-modes", default=None, help="comma list of silu modes to sweep (default: --silu-mode)")
p.add_argument("--range-pen", type=float, default=0.0, help="ft: weight of mean relu(|gate| - c)^2")
p.add_argument("--train-mlp", action="store_true", help="ft: also fully train the MLP weights (frozen teacher copy)")
p.add_argument("--lr-mlp", type=float, default=2e-5)
p.add_argument("--cap-poly4", action="store_true", help="HE: soft-cap by the degree-4 power-basis fit Cerium evaluates")
p.add_argument("--cap-poly-deg", type=int, choices=[4, 7], default=4, help="HE cap polynomial degree (7: the c=12 fit used on the GPU)")
p.add_argument("--cap-poly-range", choices=["cerium", "calib"], default="cerium",
               help="fit range of the degree-4 cap: Cerium's |s| <= 23.8, or each layer's calibrated |s| max")
p.add_argument("--recip-wide", action="store_true", help="cerium profile, but the softmax 1/x is the wide-range Newton/Goldschmidt division")
p.add_argument("--profile", choices=["cheb", "cerium"], default="cheb", help="HE stand-ins: Chebyshev/Newton fits or Cerium's circuits")
p.add_argument("--eval-data", default="wikitext", help="comma list: wikitext, c4")
p.add_argument("--c4", default=os.path.expanduser("~/he-harness/c4-validation.00000-of-00008.json.gz"))
p.add_argument("--c4-tokens", type=int, default=600000)
p.add_argument("--seed", type=int, default=0, help="ft seed; also shifts the calibration windows")
p.add_argument("--anneal-frac", type=float, default=0.0, help="F0anneal: fraction of steps to ramp SiLU -> identity")
p.add_argument("--block-distill", type=float, default=0.0, help="ft: weight of per-block hidden-state MSE")
p.add_argument("--eval-at", default="", help="ft: comma list of steps for checkpoint evals (exact ppl)")
p.add_argument("--fit", choices=["uniform", "weighted"], default="uniform")
p.add_argument("--ft-he", action="store_true", help="train through the HE stand-ins (fitted on a collect pass before ft)")
p.add_argument("--he-breakdown", action="store_true", help="also HE ppl with one kind of stand-in at a time")
args = p.parse_args()

from transformers import AutoModelForCausalLM, AutoTokenizer

H.patch_classes()
H.CTX.he.update(poly_degree=args.poly_degree, exp_r_max=args.exp_r_max, bos_exact=bool(args.bos_exact), fit=args.fit, recip_iters_max=args.recip_iters_max,
                silu_mode=args.silu_mode, silu_c_factor=args.silu_c_factor, sigmoid_fit=args.sigmoid_fit,
                sigmoid_floor=args.sigmoid_floor, profile=args.profile,
                recip_wide=args.recip_wide, cap_poly4=args.cap_poly4, cap_poly_range=args.cap_poly_range,
                cap_poly_deg=args.cap_poly_deg)
H.CTX.bos_exact = bool(args.bos_exact)
dev = args.device
tok = AutoTokenizer.from_pretrained(args.model)
bos = tok.bos_token_id
test_ids = H.load_tokens(tok, args.data, "test")
train_ids = H.load_tokens(tok, args.data, "train")
def nseq_for(ids, L):
    return args.nseq if args.nseq > 0 else len(ids) // (L - 1)
evals = {L: H.eval_seqs(test_ids, L, nseq_for(test_ids, L), bos) for L in (128, 512)}
extra_evals = {}
if "c4" in args.eval_data.split(","):
    import gzip
    docs = []
    with gzip.open(args.c4, "rt") as fh:
        for line in fh:
            docs.append(json.loads(line)["text"])
            if len(docs) >= 3000:
                break
    c4_ids = torch.tensor(tok("\n\n".join(docs), add_special_tokens=False)["input_ids"][:args.c4_tokens])
    extra_evals["c4"] = {L: H.eval_seqs(c4_ids, L, nseq_for(c4_ids, L), bos) for L in (128, 512)}
calib = H.random_windows(train_ids, 512, args.ncalib, bos, torch.Generator().manual_seed(1234 + args.seed))
commit = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "COMMIT")).read().strip() \
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "COMMIT")) else "unknown"
outdir = os.path.join(args.out, args.trial)
os.makedirs(outdir, exist_ok=True)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load():
    m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float32, attn_implementation="eager", use_kernels=False).to(dev)
    m.config.use_cache = False
    return m


def measure(model, tag, ranges):
    """Exact ppl, then (if --he on) collect ranges on calib, fit stand-ins, HE-realistic ppl."""
    H.CTX.f3diag = {}
    r = {"exact": {f"ppl{L}": H.ppl(model, s, 16 if L == 128 else 8) for L, s in evals.items()}}
    for name, ev in extra_evals.items():
        r["exact"].update({f"{name}_ppl{L}": H.ppl(model, s, 16 if L == 128 else 8) for L, s in ev.items()})
    log(f"{tag} exact {r['exact']}")
    if args.he == "on":
        ranges[tag] = H.collect(model, calib)
        H.CTX.mode = "he"
        H.CTX.f3diag = {k: v for k, v in H.CTX.f3diag.items() if k.startswith("exact")}
        H.CTX.he_obs = {}
        r["he"] = {f"ppl{L}": H.ppl(model, s, 16 if L == 128 else 8) for L, s in evals.items()}
        r["he_observed_range"] = {k: v for k, v in H.CTX.he_obs.items()}
        rec = [v for k, v in H.CTX.he_obs.items() if k.endswith(".recip")]
        if rec:   # softmax row sums incl. the floor, over all layers and both eval lengths
            r["softmax_rowsum_range"] = dict(min=min(v[0] for v in rec), max=max(v[1] for v in rec),
                                             dynamic_range_log2=math.log2(max(v[1] for v in rec) / max(min(v[0] for v in rec), 1e-30)))
        r["f3_gate_beyond_R"] = {k: dict(frac=v[0] / max(v[1], 1), n=v[0], max_abs=v[2]) for k, v in H.CTX.f3diag.items()}
        for name, ev in extra_evals.items():
            r["he"].update({f"{name}_ppl{L}": H.ppl(model, s, 16 if L == 128 else 8) for L, s in ev.items()})
        r["he"]["fits"] = {k: {a: b for a, b in v.items() if not torch.is_tensor(b)} for k, v in H.CTX.fits.items()}
        r["he"]["out_of_range_frac"] = {k: v[0] / max(v[1], 1) for k, v in H.CTX.oor.items()}
        if args.he_breakdown:
            r["he_one_kind"] = {}
            for kind in sorted({f["kind"] for f in H.CTX.fits.values()} - {"invalid"}):
                H.CTX.he_kinds, H.CTX.fits = {kind.split("_")[0]}, {}   # silu_cerium -> silu, etc.
                r["he_one_kind"][kind] = {f"ppl{L}": H.ppl(model, s, 16 if L == 128 else 8) for L, s in evals.items()}
                log(f"{tag} he only {kind}: {r['he_one_kind'][kind]}")
            H.CTX.he_kinds = None
        if args.sweep_kind:
            r["sweep"] = {}
            keep_deg, keep_mode, keep_prof = H.CTX.he["poly_degree"], H.CTX.he["silu_mode"], H.CTX.he["profile"]
            H.CTX.he["profile"] = "cheb"   # sweeps are of the sign-free fits
            for mode in (args.sweep_modes or keep_mode).split(","):
                for d in [int(v) for v in args.sweep_degrees.split(",")]:
                    H.CTX.he.update(poly_degree=d, silu_mode=mode)
                    H.CTX.he_kinds, H.CTX.fits = {args.sweep_kind}, {}
                    v = {f"ppl{L}": H.ppl(model, s, 16 if L == 128 else 8) for L, s in evals.items()}
                    r["sweep"][f"{args.sweep_kind}:{mode}:deg{d}"] = v
                    log(f"{tag} sweep {args.sweep_kind} {mode} deg {d}: {v}")
            H.CTX.he.update(poly_degree=keep_deg, silu_mode=keep_mode, profile=keep_prof)
            H.CTX.he_kinds = None
        H.CTX.mode = "exact"
        log(f"{tag} he {({k: v for k, v in r['he'].items() if k.startswith('ppl')})}")
    return r


log("reference collect pass")
H.CTX.enabled = True
ref_model = load()
H.apply_arm(ref_model, "base", None)
H.CTX.pattern = {}
ref = H.collect(ref_model, calib, headmass=True)
del ref_model
torch.cuda.empty_cache()
json.dump(ref, open(os.path.join(outdir, "ref_ranges.json"), "w"))
ref["_pattern"] = H.CTX.pattern
H.CTX.pattern = {}

arms = list(H.ARMS) if args.arms == "all" else args.arms.split(",")
for arm in arms:
    path = os.path.join(outdir, f"{arm}.json")
    if os.path.exists(path):
        log(f"skip {arm}: {path} exists"); continue
    t0 = time.time()
    model = load()
    spec, info = H.apply_arm(model, arm, ref)
    ranges = {}
    res = dict(arm=arm, spec=spec, setup=info, mode=args.mode, commit=commit, model=args.model,
               eval=dict(dataset="wikitext-2-raw-v1 test" + ("" if args.eval_data == "wikitext" else f" + c4 validation shard 0 (first {args.c4_tokens} tokens)"),
                         nseq={L: len(s) for L, s in evals.items()}, seed=args.seed, profile=args.profile, ctx=[128, 512], bos_prepended=True,
                         calib=f"{args.ncalib}x512 train windows"),
               he_cfg=dict(H.CTX.he) if args.he == "on" else None)
    try:
        if args.mode == "scores":   # raw attention-score range per layer on the eval sets, 128 and 512 separately
            res["score_range"] = {}
            for L, sq in evals.items():
                summ = H.collect(model, sq, bs=8 if L == 128 else 4)
                per = {k.split(".")[1]: dict(min=v["min"], max=v["max"], absmax=v.get("absmax"),
                                             p99_9=v.get("p99.9"), p0_1=v.get("p0.1"))
                       for k, v in summ.items() if k.endswith(".score")}
                res["score_range"][f"ctx{L}"] = dict(per_layer=per, absmax=max(v["absmax"] for v in per.values()))
                log(f"scores ctx {L}: max |s| = {res['score_range'][f'ctx{L}']['absmax']:.2f}")
        elif args.mode == "evalft":   # HE re-evaluation of an already fine-tuned arm, no training
            pm, n_loaded = H.load_ft_state(model, os.path.join(args.out, args.ft_from, f"{arm}.ft_state.pt"))
            res["loaded"] = dict(ft_from=args.ft_from, tensors=n_loaded)
            res["ft"] = measure(pm, "ft", ranges)
        else:
            res["zero_shot"] = measure(model, "zero_shot", ranges)
        if args.mode == "ft":
            cfg = dict(steps=args.steps, batch=args.batch, seq_len=512, lr=args.lr, lr_scalar=5e-3, lr_norm=1e-4,
                       lora_r=16, distill=args.distill, seed=0, train_norm=spec["norm"] != "N0",
                       range_pen=args.range_pen, train_mlp=args.train_mlp, lr_mlp=args.lr_mlp,
                       anneal_frac=args.anneal_frac, block_distill=args.block_distill,
                       eval_at=[int(v) for v in args.eval_at.split(",") if v])
            cfg["seed"] = args.seed
            torch.manual_seed(args.seed)
            if args.ft_he:   # HE-aware ft: forward uses the stand-ins fitted on the zero-shot ranges
                cfg["ft_he"] = True
                H.collect(model, calib)
                H.CTX.mode = "he"
                _ = H.ppl(model, evals[128][:2], 2)   # instantiate every fit
                train_fits = dict(H.CTX.fits)
            ck_eval = lambda m: {f"ppl{L}": H.ppl(m, s, 16 if L == 128 else 8) for L, s in evals.items()}
            pm, tinfo = H.train(model, train_ids, cfg, bos, log, eval_fn=ck_eval)
            H.CTX.mode = "exact"
            res["train"] = dict(cfg=cfg, **tinfo)
            if not args.train_mlp:   # save the trained deltas (LoRA + variant params) for later evals
                torch.save({n_: p.detach().cpu() for n_, p in pm.named_parameters() if p.requires_grad},
                           os.path.join(outdir, f"{arm}.ft_state.pt"))
            if args.ft_he:
                H.CTX.mode, H.CTX.fits, H.CTX.oor = "he", dict(train_fits), {}
                res["ft_he_trained_fits"] = {f"ppl{L}": H.ppl(pm, s, 16 if L == 128 else 8) for L, s in evals.items()}
                res["ft_he_trained_fits"]["out_of_range_frac"] = {k: v[0] / max(v[1], 1) for k, v in H.CTX.oor.items()}
                H.CTX.mode = "exact"
                log(f"ft he (training fits) {({k: v for k, v in res['ft_he_trained_fits'].items() if k.startswith('ppl')})}")
            res["ft"] = measure(pm, "ft", ranges)
    except Exception as e:
        import traceback
        res["error"] = traceback.format_exc()[-1500:]
        log(f"ERROR {arm}: {e}")
        H.CTX.mode, H.CTX.enabled = "exact", True
    res["seconds"] = time.time() - t0
    json.dump(res, open(path, "w"), indent=1, default=str)
    json.dump(ranges, open(os.path.join(outdir, f"{arm}.ranges.json"), "w"), default=str)
    log(f"done {arm} in {res['seconds']:.0f}s")
    del model
    torch.cuda.empty_cache()

"""Markdown table of one or more trial folders: python table.py <trial_dir>... (ft trials list the ft numbers too)."""
import json, os, sys


def f(v):
    if v is None:
        return "–"
    v = float(v)
    return "inf" if v == float("inf") or v > 1e6 else (f"{v:.2f}" if v < 100 else f"{v:.0f}")


def get(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


rows = []
for td in sys.argv[1:]:
    base = json.load(open(os.path.join(td, "base.json"))) if os.path.exists(os.path.join(td, "base.json")) else {}
    for fn in sorted(os.listdir(td)):
        if not fn.endswith(".json") or fn.endswith(".ranges.json") or fn == "ref_ranges.json":
            continue
        d = json.load(open(os.path.join(td, fn)))
        r = [os.path.basename(td.rstrip("/")), d["arm"]]
        for ph in ("zero_shot", "ft"):
            for md in ("exact", "he"):
                r += [f(get(d, ph, md, "ppl128")), f(get(d, ph, md, "ppl512"))]
        b = get(base, "ft", "exact", "ppl512") or get(base, "zero_shot", "exact", "ppl512")
        own = get(d, "ft", "exact", "ppl512") or get(d, "zero_shot", "exact", "ppl512")
        r.append(f"{own / b:.2f}x" if b and own and own != float("inf") else "–")
        r.append("ERR" if "error" in d else "")
        rows.append(r)
print("| trial | arm | zs exact @128 | zs exact @512 | zs HE @128 | zs HE @512 | ft exact @128 | ft exact @512 | ft HE @128 | ft HE @512 | @512 vs base (same phase) | |")
print("|" + " --- |" * 12)
for r in rows:
    print("| " + " | ".join(r) + " |")

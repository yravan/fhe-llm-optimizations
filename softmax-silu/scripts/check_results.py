"""Check every Section 5 number (softmax and SiLU without comparisons) against results/nonlinear.json.

    python3 softmax-silu/scripts/check_results.py
"""

import json
import statistics
from pathlib import Path

RESULTS = json.loads((Path(__file__).resolve().parents[1] / "results" / "nonlinear.json").read_text())


def seconds(entry):
    return statistics.median(run["block_seconds"] for run in entry["runs"])


def change(new, old):
    return round(100 * (new / old - 1), 1)


def check_gpus(gpus):
    expected = {"a100x1": (18.40, 33.0), "h100x1": (10.66, 19.5), "b200x1": (7.49, 14.3)}
    for config, (block, bootstrap) in expected.items():
        assert abs(gpus[config]["block_seconds"] - block) < 0.006
        assert gpus[config]["bootstrap_ms"] == bootstrap
    shares = [184 * gpus[c]["bootstrap_ms"] / 1000 / gpus[c]["block_seconds"] for c in expected]
    assert 0.33 <= min(shares) and round(max(shares), 2) <= 0.35


def check_main(main):
    for entry in main.values():   # one A100 SXM4 node for every timed run in Table 1
        assert {run["gpu"] for run in entry["runs"]} == {"NVIDIA A100-SXM4-80GB"}
        assert {run["clock_verdict"] for run in entry["runs"]} == {"clean"}
    variant_node = main["P3A2c12d7k256_real"]["runs"][0]["node"]
    same_node = [run for run in main["baseline_real"]["runs"] if run["node"] == variant_node]
    assert [run["block_seconds"] for run in same_node] == [18.349, 18.345]   # Table 1: two runs on the variants' node
    assert {run["bootstraps"] for run in main["baseline_real"]["runs"]} == {184}
    baseline = {"runs": same_node}
    rows = {  # variant: (seconds, change %, bootstraps, cosine, max relative error %)
        "baseline_real": (18.35, None, 184, 0.9991, 3.02),
        "P3A2c12d7k256_real": (14.34, -21.8, 86, 0.9986, 0.72),
        "stack_P3A2c12d7k256_F3R16d20_real": (13.32, -27.4, 114, 0.9995, 1.36),
        "P3A2c12d7k1024_real": (14.38, -21.7, 85, 0.9983, 1.36),
    }
    assert {main[name]["runs"][0]["node"] for name in ("P3A2c12d7k256_real", "stack_P3A2c12d7k256_F3R16d20_real")} == {variant_node}
    for name, (time, delta, calls, cosine, error) in rows.items():
        entry = dict(main[name], runs=baseline["runs"]) if name == "baseline_real" else main[name]
        assert round(seconds(entry), 2) == time and entry["runs"][0]["bootstraps"] == calls
        if delta is not None and name != "P3A2c12d7k1024_real":
            assert change(seconds(entry), seconds(baseline)) == delta
        assert entry["check"]["prompt_tokens"] == 38
        assert round(entry["check"]["cosine"], 4) == cosine
        assert round(100 * entry["check"]["max_relative_error"], 2) == error
    # k = 1024 ran on another node: compare with that node's random-weight baseline (timing is data-oblivious).
    failed = main["P3A2c20g40repackK256dump_real"]
    assert abs(failed["check"]["cosine"]) < 1e-3   # c = 20, k = 256: output uncorrelated with the reference
    errors = failed["bootstrap_error"]
    assert round(errors["rp_bs0"]["max_error_over_max_message"], 5) == 5e-5
    assert 1e-3 < errors["rp_bs5"]["max_error_over_max_message"] < 3e-3


def check_other(other):
    sxm = [run for run in other["baseline"]["runs"] if run["node"] == "node4213"]
    pcie = [run for run in other["baseline"]["runs"] if run["node"] == "node3902"]
    sxm_seconds = statistics.median(run["block_seconds"] for run in sxm)
    assert len(sxm) == 3 and round(sxm_seconds, 3) == 18.374
    for name, delta in {"bilinear_glu": -10.6, "P1k8": -11.6, "A3d3": -25.8}.items():
        assert {run["node"] for run in other[name]["runs"]} == {"node4213"}
        assert change(seconds(other[name]), sxm_seconds) == delta
    assert other["ffn10240"]["runs"][0]["node"] == pcie[0]["node"] == "node3902"
    assert change(seconds(other["ffn10240"]), pcie[0]["block_seconds"]) == -11.6
    k1024 = RESULTS["main"]["P3A2c12d7k1024_real"]["runs"][0]
    assert k1024["node"] == "node4213" and change(k1024["block_seconds"], sxm_seconds) == -21.7


def check_quality(quality):
    base, base_zero = quality["base"], quality["base_zero_shot"]

    def delta(arm, reference, length):
        return round(100 * (arm[f"ppl{length}"] / reference[f"ppl{length}"] - 1), 1)

    assert (delta(quality["softcap_floor_c12k256"], base, 128), delta(quality["softcap_floor_c12k256"], base, 512)) == (0.9, 2.3)
    stack = quality["softcap_floor_plus_silu"]
    assert delta(stack, base, 128) == -0.4 and stack["ppl512"] is None
    exact = base["exact"]
    assert (delta(quality["bilinear_glu_20k"], exact, 128), delta(quality["bilinear_glu_20k"], exact, 512)) == (43.8, 42.3)
    assert (delta(quality["ffn_pruned_equal_cost_5k"], exact, 128), delta(quality["ffn_pruned_equal_cost_5k"], exact, 512)) == (148.8, 150.0)
    heads = quality["fixed_heads_8_groups_zero_shot"]
    assert (delta(heads, base_zero, 128), delta(heads, base_zero, 512)) == (5.4, 6.8)
    assert quality["sigmoid_attention"]["ppl128"] is None


check_gpus(RESULTS["gpu_scaling"])
check_main(RESULTS["main"])
check_other(RESULTS["other"])
check_quality(RESULTS["quality"])
print("Section 5 results match the paper.")

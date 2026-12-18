"""Verify selected arithmetic of the published aggregate summary (not the model experiment)."""
from pathlib import Path
import json, math

def require(condition, message):
    if not condition:
        raise ValueError(message)

def close(a, b, tol=1e-10):
    return math.isclose(a, b, rel_tol=0, abs_tol=tol)

def main():
    e = json.loads((Path(__file__).parent / "evidence.json").read_text(encoding="utf-8"))
    x = e["shape_dependence"]
    require(x["context_components"] == 12288, "component count")
    require(x["initial_violations"] == 4148, "initial violation count")
    require(close(x["initial_fraction"], 4148 / 12288), "violation fraction")
    require(x["min_contextual_cosine"] > .9999, "cosine")
    require(x["original"]["padding_single"] == 4372 and x["math_only"]["padding_single"] == 4542, "padding contrast")
    require(x["original"]["batch_no_padding"] == x["math_only"]["batch_no_padding"] == 4109, "batch contrast")
    for group in ("original", "math_only"):
        require(all(0 <= v <= x["context_components"] for v in x[group].values()), "shape counts")
    p = e["fixed_operator"]
    require(p["calls"] * 5 == p["hook_native_checks"], "hook/native count")
    require(p["calls"] * 28 == p["sdpa_calls_verified"], "SDPA count")
    for t in p["primary_sessions"]:
        require(close(t["elapsed_seconds"], t["noncall_overhead_seconds"] + t["interval_sum_seconds"]), "session accounting")
        require(close(t["interval_mean_seconds"] * t["calls"], t["interval_sum_seconds"]), "interval arithmetic")
    loc = e["qloc"]["methods"]
    require(close(loc["C01"]["rank"] - loc["C04"]["rank"], .0676655757222696), "QLOC rank contrast")
    require(loc["C01"]["by_stratum"]["B"]["rank"] < loc["C04"]["by_stratum"]["B"]["rank"], "balanced rank direction")
    require(loc["C01"]["by_stratum"]["I"]["rank"] > loc["C04"]["by_stratum"]["I"]["rank"], "imbalanced rank direction")
    mod = e["qmod"]
    require(sum(mod["class_counts"]) == mod["heldout_products"] == 128, "held-out class counts")
    require(mod["support_counts"][4] == 128, "support count")
    m = mod["methods"]
    for route, v in mod["routes"].items():
        target = v["target"]
        for control, c in v["comparisons"].items():
            for endpoint, key in (("nll", "loss"), ("rank", "rank")):
                q = c[endpoint]
                require(close(q["point"], m[control][key] - m[target][key]), route + " contrast " + control + " " + endpoint)
                require(close(q["point"], sum(q["by_stratum"]) / 2), "stratum average")
        require(not v["pass"] and v["falsified"], "route status")
        require(any(q["upper_adjusted"] < .05 for c in v["comparisons"].values() for q in c.values()), "exclusion criterion")
    neg = mod["negative"]
    require(not all(v["point"] >= .05 and min(v["by_stratum"]) > 0 for v in neg.values()), "negative control gate")
    require(mod["verdict"] == "NO_MATERIAL_SIGNAL_UNDER_DESIGN", "verdict")
    print("PASS: selected aggregate arithmetic and route consistency. Not an independent model replication.")
if __name__ == "__main__":
    main()

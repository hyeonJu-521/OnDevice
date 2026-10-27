import argparse
import csv
import json
from pathlib import Path

import numpy as np

COARSE_NAMES = [
    "aquatic_mammals", "fish", "flowers", "food_containers", "fruit_and_vegetables",
    "household_electrical_devices", "household_furniture", "insects", "large_carnivores",
    "large_man-made_outdoor_things", "large_natural_outdoor_scenes",
    "large_omnivores_and_herbivores", "medium_mammals", "non-insect_invertebrates", "people",
    "reptiles", "small_mammals", "trees", "vehicles_1", "vehicles_2",
]
MODELS = ("base", "prune_ft", "prune_kd")


def load_labels(root, split):
    root = Path(root)
    fine = np.load(root / f"splits/{split}_labels.npy")
    fine_to_coarse = json.loads((root / "splits/coarse_map.json").read_text(encoding="utf-8"))
    coarse = np.array([fine_to_coarse[str(f)] for f in fine])
    return fine, coarse


def correct(root, name, split, fine):
    logits = np.load(Path(root) / "logits" / f"{name}_{split}.npy")
    if logits.shape != (len(fine), 100):
        raise ValueError(f"Unexpected logits shape: {name}_{split} {logits.shape}")
    return logits.argmax(1) == fine


def true_prob(root, name, split, fine):
    logits = np.load(Path(root) / "logits" / f"{name}_{split}.npy").astype(np.float64)
    if logits.shape != (len(fine), 100):
        raise ValueError(f"Unexpected logits shape: {name}_{split} {logits.shape}")
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p[np.arange(len(fine)), fine]


def superclass_accuracy(ok, coarse):
    return np.array([ok[coarse == c].mean() * 100 for c in range(20)])


def excess_loss(base_ok, comp_ok, coarse):
    drop = (base_ok.mean() - comp_ok.mean()) * 100
    class_drop = superclass_accuracy(base_ok, coarse) - superclass_accuracy(comp_ok, coarse)
    disagreement = (base_ok != comp_ok).mean()
    per_class = np.bincount(coarse).min()
    return {
        "drop": drop,
        "class_drop": class_drop,
        "excess": class_drop - drop,
        "lost": (base_ok & ~comp_ok).sum(),
        "gained": (~base_ok & comp_ok).sum(),
        "disagreement": disagreement * 100,
        "detection_limit": 2 * np.sqrt(disagreement / per_class) * 100,
    }


def bootstrap_ci(diff, coarse, reps=1000, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    class_drop = np.empty((reps, 20))
    for c in range(20):
        d = diff[coarse == c]
        class_drop[:, c] = d[rng.integers(0, len(d), size=(reps, len(d)))].mean(1)
    # Superclasses are equal-sized, so the overall drop is the mean of the class drops.
    excess = (class_drop - class_drop.mean(1, keepdims=True)) * 100
    return np.percentile(excess, 2.5, axis=0), np.percentile(excess, 97.5, axis=0)


def diff_of(base_ok, comp_ok):
    return base_ok.astype(np.float64) - comp_ok.astype(np.float64)


def spearman(a, b):
    def rank(x):
        x = np.asarray(x)
        r = np.empty(len(x))
        r[np.argsort(x, kind="stable")] = np.arange(len(x))
        for v in np.unique(x):
            r[x == v] = r[x == v].mean()
        return r
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def show_seed(args):
    fine, coarse = load_labels(args.root, args.split)
    acc, overall, oks = {}, {}, {}
    for model in MODELS:
        ok = correct(args.root, f"{model}_s{args.seed}", args.split, fine)
        oks[model] = ok
        acc[model] = superclass_accuracy(ok, coarse)
        overall[model] = ok.mean() * 100

    print(f"s{args.seed} {args.split} accuracy (%)")
    print(f"{'superclass':33s}" + "".join(f"{m:>10s}" for m in MODELS))
    for c in range(20):
        print(f"{c:>2} {COARSE_NAMES[c]:30s}" + "".join(f"{acc[m][c]:10.1f}" for m in MODELS))
    print(f"{'   overall':33s}" + "".join(f"{overall[m]:10.1f}" for m in MODELS))

    results = {m: excess_loss(oks["base"], oks[m], coarse) for m in MODELS[1:]}
    print(f"\ns{args.seed} {args.split} excess loss (%p) = superclass drop - overall drop")
    for m, r in results.items():
        print(f"  {m}: overall drop {r['drop']:.2f} (O->X {r['lost']}, X->O {r['gained']}), "
              f"disagreement {r['disagreement']:.1f}%, detection limit {r['detection_limit']:.2f}")
    print(f"{'superclass':33s}" + "".join(f"{m + ' drop':>15s}{m + ' excess':>17s}" for m in results))
    for c in np.argsort(-results["prune_ft"]["excess"]):
        print(f"{c:>2} {COARSE_NAMES[c]:30s}" + "".join(
            f"{r['class_drop'][c]:15.1f}{r['excess'][c]:17.1f}" for r in results.values()))

    print(f"\ns{args.seed} {args.split} paired bootstrap 95% CI of excess loss ({args.reps} reps)")
    for m, r in results.items():
        diff = diff_of(oks["base"], oks[m])
        low, high = bootstrap_ci(diff, coarse, args.reps, 0)
        low2, high2 = bootstrap_ci(diff, coarse, args.reps, 1)
        gap = max(np.abs(low - low2).max(), np.abs(high - high2).max())
        weak = [COARSE_NAMES[c] for c in range(20) if low[c] > 0]
        print(f"  {m}: weak (lower > 0) = {weak or 'none'} | "
              f"max CI change with another RNG seed {gap:.2f}%p")
        for c in np.argsort(-low)[:5]:
            print(f"    {COARSE_NAMES[c]:30s} excess {r['excess'][c]:+5.1f}  CI [{low[c]:+5.1f}, {high[c]:+5.1f}]")


CSV_FIELDS = ["seed", "model", "split", "superclass", "name", "base_acc", "model_acc", "drop",
              "excess_loss", "ci_low", "ci_high", "disagreement", "detection_limit"]


def compare_seeds(args):
    root = Path(args.root)
    labels = {split: load_labels(root, split) for split in ("val", "test")}
    diffs = {m: {} for m in MODELS[1:]}
    stats = {m: {} for m in MODELS[1:]}
    for seed in args.seeds:
        rows = []
        for split, (fine, coarse) in labels.items():
            oks = {m: correct(root, f"{m}_s{seed}", split, fine) for m in MODELS}
            for m in MODELS[1:]:
                r = excess_loss(oks["base"], oks[m], coarse)
                diff = diff_of(oks["base"], oks[m])
                low, high = bootstrap_ci(diff, coarse, args.reps, 0)
                if split == "val":
                    diffs[m][seed] = diff
                    stats[m][seed] = {**r, "ci_low": low, "ci_high": high}
                base_acc = superclass_accuracy(oks["base"], coarse)
                model_acc = superclass_accuracy(oks[m], coarse)
                for c in range(20):
                    rows.append({
                        "seed": seed, "model": m, "split": split, "superclass": c,
                        "name": COARSE_NAMES[c], "base_acc": round(base_acc[c], 2),
                        "model_acc": round(model_acc[c], 2), "drop": round(r["class_drop"][c], 2),
                        "excess_loss": round(r["excess"][c], 2), "ci_low": round(low[c], 2),
                        "ci_high": round(high[c], 2), "disagreement": round(r["disagreement"], 2),
                        "detection_limit": round(r["detection_limit"], 2),
                    })
        path = root / f"results/superclass_s{seed}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    coarse = labels["val"][1]
    report = {"judged_on": "val", "seeds": args.seeds, "bootstrap_reps": args.reps, "models": {}}
    for m in MODELS[1:]:
        per_seed, weak_sets = {}, {}
        for seed, s in stats[m].items():
            weak = [int(c) for c in np.argsort(-s["ci_low"]) if s["ci_low"][c] > 0]
            weak_sets[seed] = set(weak)
            per_seed[f"s{seed}"] = {
                "overall_drop": round(s["drop"], 2),
                "disagreement": round(s["disagreement"], 2),
                "detection_limit": round(s["detection_limit"], 2),
                "weak": [{"superclass": c, "name": COARSE_NAMES[c],
                          "excess_loss": round(s["excess"][c], 2),
                          "ci": [round(float(s["ci_low"][c]), 2), round(float(s["ci_high"][c]), 2)]} for c in weak],
                "top3_excess": [COARSE_NAMES[c] for c in np.argsort(-s["excess"])[:3]],
            }
        pairs = []
        for i, a in enumerate(args.seeds):
            for b in args.seeds[i + 1:]:
                ka, kb = len(weak_sets[a]), len(weak_sets[b])
                pairs.append({"seeds": [a, b],
                              "weak_overlap": [COARSE_NAMES[c] for c in sorted(weak_sets[a] & weak_sets[b])],
                              "chance_overlap": round(ka * kb / 20, 2),
                              "excess_spearman": round(spearman(stats[m][a]["excess"],
                                                                stats[m][b]["excess"]), 3)})
        counts = np.bincount([c for s in weak_sets.values() for c in s], minlength=20)
        mean_diff = np.mean([diffs[m][s] for s in args.seeds], axis=0)
        mean_excess = np.mean([stats[m][s]["excess"] for s in args.seeds], axis=0)
        low, high = bootstrap_ci(mean_diff, coarse, args.reps, 0)
        drops = np.array([stats[m][s]["drop"] for s in args.seeds])
        report["models"][m] = {
            "overall_drop_mean": round(drops.mean(), 2),
            "overall_drop_std": round(drops.std(ddof=1), 2),
            "per_seed": per_seed,
            "weak_in_2plus_seeds": [COARSE_NAMES[c] for c in range(20) if counts[c] >= 2],
            "seed_pairs": pairs,
            "seed_mean": {
                "weak": [COARSE_NAMES[c] for c in np.argsort(-low) if low[c] > 0],
                "top5": [{"name": COARSE_NAMES[c], "excess_loss": round(mean_excess[c], 2),
                          "ci": [round(float(low[c]), 2), round(float(high[c]), 2)]}
                         for c in np.argsort(-mean_excess)[:5]],
            },
        }
    out = root / "results/weak_superclasses.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for m, r in report["models"].items():
        print(f"\n[{m}] val overall drop {r['overall_drop_mean']} +/- {r['overall_drop_std']}%p")
        for seed, s in r["per_seed"].items():
            weak = ", ".join(f"{w['name']} {w['excess_loss']:+.1f} CI {w['ci']}" for w in s["weak"]) or "none"
            print(f"  {seed}: drop {s['overall_drop']:.2f}, DL {s['detection_limit']:.2f}, "
                  f"weak: {weak} | top3 excess: {s['top3_excess']}")
        for p in r["seed_pairs"]:
            print(f"  s{p['seeds'][0]}-s{p['seeds'][1]}: weak overlap {p['weak_overlap']} "
                  f"(chance {p['chance_overlap']}), excess spearman {p['excess_spearman']:+.2f}")
        print(f"  weak in 2+ seeds: {r['weak_in_2plus_seeds'] or 'none'}")
        print(f"  seed mean weak: {r['seed_mean']['weak'] or 'none'}")
        for t in r["seed_mean"]["top5"]:
            print(f"    {t['name']:30s} {t['excess_loss']:+5.2f}  CI {t['ci']}")


def plan_b(args):
    root = Path(args.root)
    fine, coarse = load_labels(root, "val")
    report = {"metric": "correct-class softmax probability (%p)", "judged_on": "val",
              "seeds": args.seeds, "bootstrap_reps": args.reps, "models": {}}
    for m in MODELS[1:]:
        diffs, excess, ci_width, weak_sets = {}, {}, {}, {}
        for seed in args.seeds:
            diff = true_prob(root, f"base_s{seed}", "val", fine) - true_prob(root, f"{m}_s{seed}", "val", fine)
            ox = diff_of(correct(root, f"base_s{seed}", "val", fine), correct(root, f"{m}_s{seed}", "val", fine))
            class_drop = np.array([diff[coarse == c].mean() for c in range(20)]) * 100
            low, high = bootstrap_ci(diff, coarse, args.reps, 0)
            ox_low, ox_high = bootstrap_ci(ox, coarse, args.reps, 0)
            diffs[seed] = diff
            excess[seed] = class_drop - diff.mean() * 100
            ci_width[seed] = {"prob": float((high - low).mean()), "ox": float((ox_high - ox_low).mean())}
            weak_sets[seed] = [int(c) for c in np.argsort(-low) if low[c] > 0]
        mean_diff = np.mean([diffs[s] for s in args.seeds], axis=0)
        mean_excess = np.mean([excess[s] for s in args.seeds], axis=0)
        low, high = bootstrap_ci(mean_diff, coarse, args.reps, 0)
        counts = np.bincount([c for w in weak_sets.values() for c in w], minlength=20)
        pairs = {}
        for i, a in enumerate(args.seeds):
            for b in args.seeds[i + 1:]:
                pairs[f"s{a}-s{b}"] = round(spearman(excess[a], excess[b]), 3)
        report["models"][m] = {
            "overall_drop": {f"s{s}": round(float(diffs[s].mean() * 100), 2) for s in args.seeds},
            "mean_ci_width": {f"s{s}": {k: round(v, 2) for k, v in w.items()} for s, w in ci_width.items()},
            "per_seed_weak": {f"s{s}": [{"name": COARSE_NAMES[c], "excess_loss": round(float(excess[s][c]), 2)}
                                        for c in w] for s, w in weak_sets.items()},
            "weak_in_2plus_seeds": [COARSE_NAMES[c] for c in range(20) if counts[c] >= 2],
            "excess_spearman": pairs,
            "seed_mean": {
                "weak": [COARSE_NAMES[c] for c in np.argsort(-low) if low[c] > 0],
                "top5": [{"name": COARSE_NAMES[c], "excess_loss": round(float(mean_excess[c]), 2),
                          "ci": [round(float(low[c]), 2), round(float(high[c]), 2)]}
                         for c in np.argsort(-mean_excess)[:5]],
            },
        }
    out = root / "results/planb_true_prob.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for m, r in report["models"].items():
        print(f"\n[{m}] Plan B (correct-class probability), overall drop {r['overall_drop']}")
        for s, w in r["mean_ci_width"].items():
            weak = ", ".join(f"{x['name']} {x['excess_loss']:+.1f}" for x in r["per_seed_weak"][s]) or "none"
            print(f"  {s}: avg CI width prob {w['prob']:.1f} vs O/X {w['ox']:.1f}%p | weak: {weak}")
        print(f"  weak in 2+ seeds: {r['weak_in_2plus_seeds'] or 'none'}")
        print(f"  excess spearman: {r['excess_spearman']}")
        print(f"  seed mean weak: {r['seed_mean']['weak'] or 'none'}")
        for t in r["seed_mean"]["top5"]:
            print(f"    {t['name']:30s} {t['excess_loss']:+5.2f}  CI {t['ci']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--seed", type=int, default=1, choices=range(1, 6),
                        help="steps 1-4 for one seed (printed only)")
    parser.add_argument("--seeds", type=int, nargs="+", choices=range(1, 6),
                        help="step 5: all seeds, writes results/superclass_s*.csv and weak_superclasses.json")
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--plan-b", action="store_true",
                        help="with --seeds: correct-class probability instead of O/X (reference only)")
    args = parser.parse_args()
    if args.plan_b:
        plan_b(args)
    elif args.seeds:
        compare_seeds(args)
    else:
        show_seed(args)


if __name__ == "__main__":
    main()

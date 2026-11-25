import argparse
from pathlib import Path

from src import block_ft


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    data = root.parent / "real_Topic/OnDevice-main/OnDevice-main/project/runs/pruning_0.7/data"
    if args.smoke:
        block_ft.selftest()
        return
    units = ("block0", "block1", "block2")
    targets = (15, 8, 12)
    for ratio in ("05", "07"):
        models = [f"prune_ft_p{ratio}_s{seed}" for seed in range(1, 6)]
        for weight in (1, 4):
            for model in models:
                block_ft.run(root, model, units, 10, targets, data_dir=data,
                             weight=weight, device="cuda", k=6498)
            summary = block_ft.summary(root, models, units, 10, targets, weight=weight, k=6498)
            (root / f"summary_p{ratio}_w{weight}.md").write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    main()

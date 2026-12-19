import argparse
import json
import random
from numbers import Real
from pathlib import Path

import pandas as pd

from routellm.controller import Controller
from routellm.routers.routers import ROUTER_CLS

DEFAULT_BATTLES = "lmsys/lmsys-arena-human-preference-55k"
DEFAULT_SCORES = "routellm/lmsys-arena-human-preference-55k-thresholds"


def load_rows(args):
    if args.local_file is not None:
        with args.local_file.open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source if line.strip()]
        if not rows or not all(isinstance(row, dict) for row in rows):
            raise ValueError("Expected a nonempty JSONL file of objects")
        return pd.DataFrame(rows)

    from datasets import load_dataset

    default = DEFAULT_BATTLES if args.task == "generate" else DEFAULT_SCORES
    return load_dataset(args.battles_dataset or default, split="train").to_pandas()


def generate_scores(args, rows):
    if "prompt" not in rows:
        raise ValueError("Missing prompt column")
    prompts = rows["prompt"]
    if args.local_file is not None:
        if not all(isinstance(prompt, str) for prompt in prompts):
            raise ValueError("Local prompts must be strings")
        random.seed(0)
    else:
        prompts = prompts.map(lambda x: json.loads(x)[0])

    config = None
    if args.config:
        import yaml

        with open(args.config, encoding="utf-8") as source:
            config = yaml.safe_load(source)

    if any(not ROUTER_CLS[name].NO_PARALLEL for name in args.routers):
        from pandarallel import pandarallel

        pandarallel.initialize(progress_bar=True)
    controller = Controller(
        routers=args.routers,
        config=config,
        strong_model="strong",
        weak_model="weak",
    )
    scores = pd.DataFrame(
        {
            name: controller.batch_calculate_win_rate(prompts, name)
            for name in args.routers
        }
    )
    # Keep prompts out of the artifact and preserve full score precision.
    with args.output.open("x", encoding="utf-8") as output:
        for row in scores.to_dict(orient="records"):
            print(json.dumps(row, allow_nan=False), file=output)


def calibrate(rows, router, target):
    if router not in rows:
        raise ValueError(f"Missing score column for {router}")
    scores = rows[router]
    if scores.empty or not all(
        isinstance(x, Real) and not isinstance(x, bool) and 0 <= x <= 1 for x in scores
    ):
        raise ValueError(f"Expected finite numeric scores in [0, 1] for {router}")

    # Router.route chooses strong on equality. A score of 1 cannot be
    # excluded by any valid threshold, even for a zero-percent target.
    threshold = float(scores.quantile(1 - target)) if target else 1.0
    return threshold, (scores >= threshold).mean()


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--battles_dataset", help="Hosted battles or score dataset")
    source.add_argument(
        "--local-file",
        type=Path,
        help="Local JSONL prompts (generate) or scores (calibrate)",
    )
    parser.add_argument("--output", type=Path, help="New local score file for generate")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--routers",
        nargs="+",
        type=str,
        default=["random"],
        choices=list(ROUTER_CLS.keys()),
    )
    parser.add_argument("--strong-model-pct", type=float)
    parser.add_argument(
        "--task", type=str, choices=["generate", "calibrate"], default="calibrate"
    )
    args = parser.parse_args()

    if args.task == "calibrate":
        if args.strong_model_pct is None or not 0 <= args.strong_model_pct <= 1:
            parser.error("calibrate requires --strong-model-pct between 0 and 1")
    else:
        if not args.output or args.output.exists():
            parser.error("generate requires --output pointing to a new file")
        if args.local_file and set(args.routers) - {"length", "random"}:
            parser.error("Local generation supports only length and random")

    try:
        rows = load_rows(args)
        if args.task == "generate":
            generate_scores(args, rows)
        else:
            for router in args.routers:
                target = args.strong_model_pct
                threshold, observed = calibrate(rows, router, target)
                print(
                    f"Target {target:.2%} strong model calls for {router}, threshold = {threshold}"
                )
                print(f"Observed strong model share = {observed:.2%}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

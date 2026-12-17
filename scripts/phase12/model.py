"""Build or verify one stage of the Phase XII Freiburg1 Room reconstruction."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("survey", "seed", "train", "evaluate"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    raw = args.raw.resolve(strict=True)
    if args.stage == "survey":
        from .model_survey import build_survey

        build_survey(run, raw)
    elif args.stage == "seed":
        from .model_training import build_seed

        build_seed(run, raw)
    elif args.stage == "train":
        from .model_training import train_model

        train_model(run, raw)
    elif args.stage == "evaluate":
        from .model_evaluate import evaluate

        evaluate(run, raw)


if __name__ == "__main__":
    main()

"""Choose a model locally without requesting a completion."""

import argparse

from routellm.controller import Controller

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    args = parser.parse_args()

    controller = Controller(
        routers=["length"],
        strong_model="strong",
        weak_model="weak",
        config={"length": {"full_score_chars": 100}},
    )
    print(controller.route(args.prompt, router="length", threshold=0.5))

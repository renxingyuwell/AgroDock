#!/usr/bin/env python3
"""Seeded entry point for the unmodified DiffDock inference module.

DiffDock's ``inference.py`` exposes no seed argument, so reproducibility is
established here: every RNG is seeded before the official ``main()`` runs.
The DiffDock code base itself is never modified.
"""
from __future__ import annotations

import argparse
import random
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="DiffDock repository root")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--deterministic", action="store_true", default=False)
    parser.add_argument("inference_args", nargs=argparse.REMAINDER)
    arguments = parser.parse_args()

    random.seed(arguments.seed)
    import numpy as np

    np.random.seed(arguments.seed)

    import torch

    torch.manual_seed(arguments.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(arguments.seed)

    sys.path.insert(0, arguments.repo)
    from inference import get_parser, main as diffdock_main

    inference_args = arguments.inference_args
    if inference_args and inference_args[0] == "--":
        inference_args = inference_args[1:]
    if arguments.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    sys.argv = ["inference"] + inference_args
    diffdock_main(get_parser().parse_args())


if __name__ == "__main__":
    main()

"""Run as python -m scripts.train_models from the repository root."""
import argparse

from src.forecasting import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 7),
                        help="Number of regions to train concurrently")
    train(parser.parse_args().workers)

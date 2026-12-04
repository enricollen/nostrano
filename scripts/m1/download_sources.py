"""M1: download the raw sources. Resumable: rerun to continue after an interruption.

Example:
    nohup python scripts/m1/download_sources.py > $NOSTRANO_ROOT/logs/m1_download.log 2>&1 &
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from nostrano.corpus.download import download_benchmark_corpora, download_normattiva, download_wikipedia


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=Path, default=Path("configs/sources.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--only", choices=["wiki", "normattiva", "benchmarks"], nargs="*",
                        default=["wiki", "normattiva", "benchmarks"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = yaml.safe_load(args.sources.read_text())
    if "normattiva" in args.only:
        download_normattiva(cfg["normattiva"], args.raw_dir)
    if "wiki" in args.only:
        download_wikipedia(cfg["wiki"], args.raw_dir)
    if "benchmarks" in args.only:
        for name, path in download_benchmark_corpora(cfg["benchmarks"]).items():
            logging.info("benchmark %s: %s", name, path)
    logging.info("FATTO")


if __name__ == "__main__":
    main()

import logging
import subprocess
import sys
from pathlib import Path


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_step(script_name):
    """Run one project analysis script."""
    script_path = PROJECT_ROOT / "src" / script_name

    logger.info("Running %s", script_name)

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_ROOT,
        check=True,
    )

    logger.info("%s completed successfully", script_name)
    return result


def main():
    logger.info("Market Data Explorer pipeline started")
    logger.info("Pipeline controller initialized")

    steps = [
        "returns.py",
        "statistics.py",
        "volatility.py",
        "factor_analysis.py",
        "backtest.py",
        "dashboard.py",
    ]

    for step in steps:
        run_step(step)

    logger.info("All pipeline stages completed")


if __name__ == "__main__":
    main()
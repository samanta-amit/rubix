from __future__ import annotations

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))


def run_demo():

    from rubix_config import RubixConfig
    from rubix_controller import RubixController

    print("=" * 60)
    print("  Rubix – Quick Demo (20 ticks)")
    print("=" * 60)
    cfg  = RubixConfig(sim_tick_s=5, initial_pool_size=3, max_pool_size=20)
    ctrl = RubixController(cfg)
    logs = ctrl.run(n_ticks=20)
    summary = ctrl.summary()

def main():
    parser = argparse.ArgumentParser(description="Rubix Serverless ML Scaling")
    parser.add_argument("--demo",  action="store_true",
                        help="Run a quick 20-tick demo")
    args = parser.parse_args()

    if args.demo:
        run_demo()


if __name__ == "__main__":
    main()

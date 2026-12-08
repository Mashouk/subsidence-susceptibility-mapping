"""Entry point of the land-subsidence susceptibility system (Tulare-Corcoran area, San Joaquin Valley, California).

    python main.py              train the model if needed (about 5 s), then start the map app
    python main.py --retrain    retrain the model from the data first, then start the app

The map app opens on http://127.0.0.1:7860 and Prometheus metrics are served on http://127.0.0.1:8000/metrics.
Every path in the code is relative to src/, so this script switches to src/ first and can be started from anywhere.

Optional environment variables:
    SUBSIDENCE_DATA   label file to serve (default data/v2/subsidence_dataset_processed.csv, the reset-aware label;
                      data/subsidence_dataset_processed.csv is the label as built for Milestone 4)
    REVIEW_CODE       code that opens the Review tab (default "review"; set your own before sharing the app)
    PORT              port of the map app (default 7860)
    METRICS_PORT      port of the Prometheus metrics endpoint (default 8000)
"""
import argparse
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Train (if needed) and serve the subsidence susceptibility map app.")
    parser.add_argument("--retrain", action="store_true", help="retrain the model from the data before serving")
    args = parser.parse_args()

    os.chdir(HERE)
    sys.path.insert(0, str(HERE))
    import prepare

    meta = prepare.build(force=args.retrain)
    print(f"Model ready: label {meta['label_version']}, {meta['n_train_cells']} training cells, "
          f"cross-validated macro-F1 {meta['oof_macro_f1']:.4f} (files in src/{prepare.OUT}/)", flush=True)
    runpy.run_path(str(HERE / "app.py"), run_name="__main__")


if __name__ == "__main__":
    main()

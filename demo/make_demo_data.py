"""Build the small replay file the demo uses, from the real N-CMAPSS file.

    python demo/make_demo_data.py

Writes ``demo/replay.npz`` (every flight of test engines 11, 14 and 15, as the API would receive
it) and copies the champion bundle to ``demo/champion.pt``. Run it where the data file is.
NASA's N-CMAPSS data is public.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engineguard.benchmark import load  # noqa: E402
from engineguard.serving import Predictor  # noqa: E402
from engineguard.train import TEST_UNITS  # noqa: E402


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "benchmark.yaml").read_text())
    bundle = ROOT / "artifacts" / "champion.pt"
    columns = Predictor.load(bundle).columns
    test, _, _ = load(str(ROOT / cfg["data"]["path"]), "test", cfg, TEST_UNITS)
    test = test.sort_values(["unit", "cycle"], kind="stable")
    out = ROOT / "demo" / "replay.npz"
    np.savez_compressed(
        out,
        columns=np.array(columns),
        readings=test[columns].to_numpy(np.float32),
        unit=test["unit"].to_numpy(np.int32),
        cycle=test["cycle"].to_numpy(np.int32),
        rul=test["RUL"].to_numpy(np.float32),
        flight_class=test["Fc"].to_numpy(np.int8),
    )
    shutil.copy(bundle, ROOT / "demo" / "champion.pt")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB) and demo/champion.pt")


if __name__ == "__main__":
    main()

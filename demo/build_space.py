"""Assemble a self-contained folder to upload to a Hugging Face Streamlit Space.

    python demo/build_space.py            # writes demo/_space/ (gitignored)

The folder holds the app, the model bundle, the replay data, the project code it imports
(src/engineguard) and the Space's README with its settings header. Nothing is uploaded.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
OUT = DEMO / "_space"

HEADER = """---
title: EngineGuard
emoji: ✈️
colorFrom: blue
colorTo: gray
sdk: streamlit
sdk_version: "{streamlit}"
python_version: "3.11"
app_file: app.py
pinned: false
---

"""


def main() -> None:
    import streamlit

    for needed in ("champion.pt", "replay.npz"):
        if not (DEMO / needed).exists():
            raise SystemExit(f"demo/{needed} is missing: run python demo/make_demo_data.py first")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    for name in ("app.py", "champion.pt", "replay.npz", "requirements.txt"):
        shutil.copy(DEMO / name, OUT / name)
    shutil.copytree(ROOT / "src" / "engineguard", OUT / "src" / "engineguard",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    body = (DEMO / "README.md").read_text(encoding="utf-8").split("<!-- space-body -->", 1)[-1]
    (OUT / "README.md").write_text(HEADER.format(streamlit=streamlit.__version__) + body.lstrip(),
                                   encoding="utf-8")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"wrote {OUT} ({size:.1f} MB)")


if __name__ == "__main__":
    main()

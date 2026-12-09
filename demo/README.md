# EngineGuard demo

A small Streamlit app that replays one of the three held-out test engines (11, 14, 15) flight by
flight: the predicted remaining useful life, its 90% band, the true value, and a drift flag. It
runs the same `Predictor` and `DriftMonitor` as the API, and computes band coverage and drift per
engine live, so nothing on the page is hard-coded.

```bash
python demo/make_demo_data.py     # once, where the N-CMAPSS file is: writes replay.npz, champion.pt
uv pip install -e ".[demo]"       # streamlit and matplotlib (plus the project's own dependencies)
streamlit run demo/app.py         # then open the address it prints
```

`replay.npz` (6.7 MB, NASA's public simulation data) and `champion.pt` (0.2 MB) are committed, so
the app needs neither the 2 GB data file nor an MLflow server.

## Putting it online (free): Streamlit Community Cloud

This is done in the website with your own GitHub login, so no token is shared with anyone.

1. Make sure the GitHub repository can be read by Streamlit (public, or grant access when asked).
2. Go to https://share.streamlit.io, sign in with GitHub, and choose **Create app**.
3. Repository: `prabhav001/EngineGuard`, branch `main`, main file path: `demo/app.py`.
4. Under advanced settings choose Python 3.11. Streamlit looks for a requirements file next to
   the main file, which is `demo/requirements.txt` (CPU-only PyTorch, so the build is small). The first build takes a few minutes.
5. Put the app's URL at the top of the project README.

Why not Hugging Face Spaces: as of this writing its free tier no longer offers Streamlit, and
Gradio and Docker Spaces on the free hardware need a paid PRO subscription.

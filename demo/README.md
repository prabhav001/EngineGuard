# EngineGuard demo

A small Streamlit app that replays one of the three held-out test engines (11, 14, 15) flight by
flight: the predicted remaining useful life, its 90% band, the true value, and a drift flag. It
runs the same `Predictor` and `DriftMonitor` as the API.

```bash
python demo/make_demo_data.py     # once, where the N-CMAPSS file is: writes replay.npz, champion.pt
streamlit run demo/app.py         # run it locally
python demo/build_space.py        # assemble demo/_space/ for a Hugging Face Space
```

## Deploying to a Hugging Face Space

Nothing here uploads anything by itself. After `build_space.py`, log in with your own account
and upload the assembled folder:

```bash
hf auth login                                         # interactive; paste your write token there
hf repo create <you>/engineguard --repo-type space --space-sdk streamlit
hf upload <you>/engineguard demo/_space . --repo-type space
```

Then put the Space's URL at the top of the project README.

<!-- space-body -->
# EngineGuard

Predicts how many flights a turbofan engine has left, with a 90% prediction band and a drift
warning. Replays held-out engines from NASA's N-CMAPSS DS02 simulation data. The model is a small
CNN trained on four engines; it never saw the engines shown here.

Source and write-up: the EngineGuard repository (`docs/DECISIONS.md` lists what worked and what
did not).

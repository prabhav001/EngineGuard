# Data

EngineGuard uses one file from NASA's N-CMAPSS dataset: `N-CMAPSS_DS02-006.h5`.

1. Download the N-CMAPSS archive from NASA's open data portal:
   [CMAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).
   The page also hosts the original 2008 C-MAPSS files (`train_FD001.txt` etc.); you need the
   newer N-CMAPSS set, which contains the `.h5` files. If the portal is down, the
   [N-CMAPSS_DL README](https://github.com/mohyunho/N-CMAPSS_DL) links a mirror.
2. Extract `N-CMAPSS_DS02-006.h5` into this folder: `data/N-CMAPSS_DS02-006.h5`.
3. Record its checksum below so every run can be traced to the exact file:

```bash
sha256sum data/N-CMAPSS_DS02-006.h5
```

| File | SHA-256 |
| --- | --- |
| N-CMAPSS_DS02-006.h5 | _fill in_ |

The file is gitignored. Never commit it.

# Data directory

## NinaPro

Register at https://ninapro.hevs.ch/ and download:

| Database | Subjects | Purpose in this project |
|----------|----------|------------------------|
| DB2 | 40 intact-limb | Primary decoder training |
| DB3 | 11 transradial amputees | Clinical generalization check |
| DB6 | 10 intact-limb, 5 days × 2 sessions | Drift / electrode-shift stress test |

Place each database in its own subfolder:

```
data/
  DB2/
    S1_E1_A1.mat
    S1_E2_A1.mat
    S1_E3_A1.mat
    ...
  DB3/
    ...
  DB6/
    ...
```

Each .mat file contains:
- `emg`         — (N, 12) float, 2000 Hz
- `restimulus`  — (N, 1)  int,   movement label (0 = rest)
- `rerepetition`— (N, 1)  int,   repetition index (1–6)

## Synthetic fallback

All notebooks default to `USE_SYNTHETIC = True`.
Set to `False` and point `DATA_DIR` at the correct subfolder once data is downloaded.
No data files need to be present to run the notebooks in synthetic mode.

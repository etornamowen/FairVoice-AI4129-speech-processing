# Data

## CREMA-D (required)
Crowd-sourced Emotional Multimodal Actors Dataset — Cao et al., IEEE Trans. Affective Computing, 2014.
Licence: Open Database License (ODbL 1.0) / Database Contents License (DbCL 1.0).

The raw audio (~600 MB) is **not** stored in the Git repository. To obtain it:

1. Official repository: https://github.com/CheyneyComputerScience/CREMA-D
   (the audio files are stored with Git LFS: `git lfs install`, then clone the repository), or the
   Kaggle mirror: https://www.kaggle.com/datasets/ejlok1/cremad
2. Place the files so that these paths exist:

```
data/raw/crema_d/AudioWAV/1001_DFA_ANG_XX.wav   ... (7,442 .wav files)
data/raw/crema_d/VideoDemographics.csv          (actor sex, race, ethnicity, age - required)
data/raw/crema_d/summaryTable.csv               (crowd perception votes - optional, used in error analysis)
```

Alternatively set `export CREMA_D_DIR=/path/to/crema_d`.

## Folders created by `python run_pipeline.py`
* `processed/manifest.csv` – one row per clip: labels, speaker, demographics, audio checks, human votes
* `processed/speaker_splits.csv` – hold-out split and 5-fold CV fold of every actor
* `features/features_f16.npy` – cached (clips × 84 channels × 350 frames) features (not committed; regenerated)
* `features/feature_index.csv`, `features/feature_config.json` – per-clip statistics and the extraction settings

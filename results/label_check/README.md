# Label check

- `sample.csv`: 300 seconds (5 min), drawn at random from the 34 films (`scripts/make_label_check.py`, seed 0).
- `face_visual.csv`: face labels for these seconds. **An AI agent (Claude) made them by eye from contact sheets. A person did not make them.** The agent did not see the detector output for these seconds, and it committed the labels before the comparison.
  - `human`: a real human face with visible features, front or side view.
  - `drawn`: only a drawn face (cartoon, printed picture).
  - `unclear`: a person is visible, but the face is very small, dark, hidden or turned away.
  - `none`: no face.
- `agreement.json`: the comparison (`scripts/check_labels.py`).

## What the check changed

- **Face threshold.** The first run used a score of 0.6 and found "faces" in 8 of the 184 `none` seconds (hubcaps, engine parts). A score of 0.7 removes all 8 and loses no `human` second. The threshold was chosen on this same sample, so the precision and recall in `agreement.json` are optimistic.
- **Speech.** In some films Silero gives no speech for many seconds in which Whisper writes coherent narration (`Corvairi1960`) or song words (`InMyMerr1932`). Whisper writes "." tokens in one cartoon (`Adventur1948`); the script ignores tokens with no letter or digit. `labels.parquet` has the two labels (`speech`, `speech_words`) and `speech_sure`, which is true when they agree.

## Limits

- No person has checked the labels. The speech labels have no check by ear. `agreement.json` compares two speech models. That is agreement, not accuracy.
- The detector also finds some drawn faces, and small or hidden faces of real people. Use the `unclear` and `drawn` counts to judge this.

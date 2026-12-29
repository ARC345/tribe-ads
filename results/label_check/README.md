# Label check

- `sample.csv`: 300 seconds (5 min), drawn at random from the 34 films (`scripts/make_label_check.py`, seed 0).
- `face_visual.csv`: face labels for these seconds. **An AI agent (Claude) made them by eye from contact sheets. A person did not make them.** The agent did not see the detector output for these seconds, and it committed the labels before the comparison.
  - `human`: a real human face with visible features, front or side view.
  - `drawn`: only a drawn face (cartoon, printed picture).
  - `unclear`: a person is visible, but the face is very small, dark, hidden or turned away.
  - `none`: no face.
- `agreement.json`: the comparison (`scripts/check_labels.py`).

The speech labels have no check by ear yet. `agreement.json` compares them with the word times of the Whisper transcripts that archive.org publishes. That is agreement between two models, not accuracy.

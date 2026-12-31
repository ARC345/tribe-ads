# TRIBE v2 on public-domain ads: face and speech

[![52-brains week 01](https://img.shields.io/badge/52--brains-week%2001-6f42c1)](https://arc345.github.io/blog/category/52-brains/) ![status](https://img.shields.io/badge/status-work%20in%20progress-orange)

Part of [52-brains](https://arc345.github.io/blog/category/52-brains/): one open wellness and brain-AI project each week.

## Question

TRIBE v2 (Meta, 2026) predicts fMRI responses of the human cortex to video, audio and text. Do its predicted responses in face-selective and speech-selective cortex follow what is on screen in real advertising films?

The test: in public-domain Prelinger ads (archive.org), the predicted response of each region must separate seconds with faces from seconds without faces (and seconds with speech from seconds without speech). The target is an AUC above 0.7. A circular-shift control must stay near 0.5.

This is a validity check of a model. It makes no claim about persuasion, attention, liking or purchase. The maps are model predictions, not brain measurements.

## Method

1. **Stimuli.** `tribe_ads.catalog` reads the archive.org catalogue (collection `prelinger`, subject `advertising`) and keeps the public-domain items. On 2026-12-27 it found 99 items, and 89 of them have a runtime (46,237 s in total). The shortest films come first until the GPU budget is full. See `results/catalog.csv`.
2. **Predictions.** TRIBE v2 runs on a Kaggle GPU (`kaggle/`). Its output has one value for each second and each of the 20,484 vertices of the fsaverage5 cortex. TRIBE v2 already shifts its output 5 s back to compensate for the haemodynamic lag, so row t belongs to second t of the film. The runs use video and audio only: the text encoder is gated, and access is not granted yet. In float32, a T4 needs 32 s of compute for each second of film, almost all of it in V-JEPA 2 (`results/speed_v1.json`). `kaggle/tribe-predict` runs V-JEPA 2 in mixed precision, which needs 9 s. The run gave predictions for 29 of the 34 labelled films (4,741 s). The GPU time limit removed the 5 longest films. For one film, the relative error against float32 is 0.08% (`results/predict_v2.json`).
3. **Labels.** `tribe_ads.labels` labels each second of the 34 shortest films (`results/labels.parquet`). Face: the YuNet detector on 2 frames per second. Speech: the Silero voice activity detector, and the word times of the Whisper transcripts from archive.org. The two speech sources disagree in 21% of the seconds, most in a cartoon, a sing-along film and a car test film, so `speech_sure` marks the seconds where the two agree. An AI agent checked the face labels by eye on 300 random seconds; no person has checked the labels yet. See `results/label_check/`.
4. **Regions.** `tribe_ads.roi` takes the regions from the HCP-MMP1.0 atlas on fsaverage5 (`results/rois.json`). They were fixed before the first region mean was calculated. Face: the fusiform face complex (FFC). Speech: A5 and the four STS parcels (STSda, STSdp, STSva, STSvp). Controls: V1 and A1. The atlas gives group-average areas from anatomy and function. It is not a face or speech localiser. `tribe_ads.preds` averages the predictions over each region.
5. **Statistics.** `tribe_ads.analysis` was written before the first region mean of the full run was calculated. It calculates the AUC inside each film and takes a weighted mean over the films, so a baseline difference between films cannot change the result. The null shifts the response of each film in a circle by 10 s or more (1,000 times). The 95% intervals come from a bootstrap over films. There are two primary tests: the face region for faces, and the speech region for speech. The target is an AUC above 0.7 with p below 0.025. The speech tests use only the `speech_sure` seconds.

## Results

These are preliminary results. The values are TRIBE v2 predictions, not brain measurements.

- **Speech: the target is met.** The predicted response of the speech region separates seconds with and without speech (AUC 0.805). The primary auditory control A1 also carries speech information, but less (0.681).
- **Faces: the target is not met.** The predicted response of the face region is above the shift null (AUC 0.591), but it is below the target of 0.7.
- **The face result is not specific to the face region.** The speech region separates the face seconds at least as well (0.617). A possible cause is that people in these films often speak when their faces are visible. This analysis does not test that cause.

| Label | Region | Test | AUC | 95% interval | Null 95% range | p | Films |
|---|---|---|---|---|---|---|---|
| face | face | primary | 0.591 | 0.520 to 0.654 | 0.436 to 0.542 | 0.001 | 25 |
| face | speech | control | 0.617 | 0.540 to 0.683 | 0.442 to 0.531 | 0.001 | 25 |
| face | visual control | control | 0.464 | 0.428 to 0.505 | 0.453 to 0.554 | 0.947 | 25 |
| face | auditory control | control | 0.510 | 0.459 to 0.562 | 0.456 to 0.546 | 0.345 | 25 |
| speech | speech | primary | 0.805 | 0.762 to 0.847 | 0.434 to 0.516 | 0.001 | 28 |
| speech | face | control | 0.465 | 0.426 to 0.512 | 0.455 to 0.539 | 0.930 | 28 |
| speech | visual control | control | 0.427 | 0.394 to 0.468 | 0.467 to 0.545 | 1.000 | 28 |
| speech | auditory control | control | 0.681 | 0.624 to 0.744 | 0.450 to 0.531 | 0.001 | 28 |

Each film is one unit: the AUC is calculated inside the film, then averaged with weights. A film counts only if it has seconds of both classes. With 1,000 shifts, the smallest possible p is 0.001. The primary tests, the regions and the target were fixed before the analysis. The control rows have no correction for multiple tests. `results/auc.json` has the value of each film.

## Limits

- The circular-shift test is too permissive. With smooth random noise in place of the predictions, p is below 0.025 in 2.0% to 5.8% of the simulations (`results/null_check.json`). The largest AUC of the noise is 0.588. The face result (0.591) is only a little above it, so read its p value with care.
- The face labels have errors: precision 0.84 and recall 0.82 on 300 seconds that an AI agent checked by eye. Label errors usually move an AUC toward 0.5. No person has checked the speech labels by ear.
- The 5 longest labelled films have no predictions, because the GPU time limit came first.
- The regions are group-average atlas areas, not localisers of one person.
- The runs use video and audio only, without the text input of TRIBE v2.

## Reproduce

```bash
uv sync
uv run pytest
uv run python -m tribe_ads.labels      # downloads 0.7 GB of films, then labels them
uv run python scripts/check_labels.py
uv run python -m tribe_ads.roi         # downloads the atlas, then writes results/rois.json
kaggle kernels push -p kaggle/tribe-predict --accelerator NvidiaTeslaT4
uv run python -m tribe_ads.preds <folder with the kernel output>
uv run python scripts/check_null.py    # is the null calibrated? (about 2 min on 4 cores)
uv run python -m tribe_ads.analysis    # writes results/auc.json
uv run python scripts/results_table.py # prints the table above
```

## How this was made

I chose the question, directed the work and reviewed the results. An AI research agent (Claude) wrote most of the code under my direction. Commits that it co-wrote carry a `Co-Authored-By` trailer.

Built by Arnav Rastogi, co-founder of Osmeris.

## Citation

See `CITATION.cff`.

## Licence

Code: Apache-2.0. Report and figures: CC BY 4.0.

### Licence of dependencies

- TRIBE v2 code and weights are CC BY-NC 4.0. Use this project for non-commercial research only.
- The TRIBE v2 text encoder uses Meta Llama 3.2 (gated; its own licence applies).
- YuNet (OpenCV Zoo) and Silero VAD are MIT. The scripts download the model files; this repo does not contain them.
- The HCP-MMP1.0 atlas (Glasser et al., 2016, https://doi.org/10.1038/nature18933) comes from WU-Minn HCP data. The HCP Open Access Data Use Terms apply to it. The script downloads it from OpenNeuro ds000248; this repo does not contain it.
- The Prelinger films are public domain (archive.org licence URL `publicdomain`).

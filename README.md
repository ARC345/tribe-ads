# TRIBE v2 on public-domain ads: face and speech

[![52-brains week 01](https://img.shields.io/badge/52--brains-week%2001-6f42c1)](https://arc345.github.io/blog/category/52-brains/)

Part of [52-brains](https://arc345.github.io/blog/category/52-brains/): one open wellness and brain-AI project each week.

**Short answer: yes for speech, no for faces.** The predicted response of the speech region separates seconds with and without speech (AUC 0.805, target 0.7). The predicted response of the face region separates seconds with and without faces only weakly (AUC 0.591), and the speech region does this at least as well. Five more films, tested later with the same code, agree: 0.871 for speech and 0.546 for faces.

[Live demo](https://huggingface.co/spaces/ARC345/tribe-ads) · [Report (PDF)](report/report.pdf)

## Question

TRIBE v2 (Meta, 2026) predicts fMRI responses of the human cortex to video, audio and text. Do its predicted responses in face-selective and speech-selective cortex follow what is on screen in real advertising films?

The test: in public-domain Prelinger ads (archive.org), the predicted response of each region must separate seconds with faces from seconds without faces (and seconds with speech from seconds without speech). The target is an AUC above 0.7. A circular-shift control must stay near 0.5.

This is a validity check of a model. It makes no claim about persuasion, attention, liking or purchase. The maps are model predictions, not brain measurements.

## Method

1. **Stimuli.** `tribe_ads.catalog` reads the archive.org catalogue (collection `prelinger`, subject `advertising`) and keeps the public-domain items. On 2026-12-27 it found 99 items, and 89 of them have a runtime (46,237 s in total). The shortest films come first until the GPU budget is full. See `results/catalog.csv`.
2. **Predictions.** TRIBE v2 runs on a Kaggle GPU (`kaggle/`). Its output has one value for each second and each of the 20,484 vertices of the fsaverage5 cortex. TRIBE v2 already shifts its output 5 s back to compensate for the haemodynamic lag, so row t belongs to second t of the film. The runs use video and audio only: the text encoder is gated, and the one attempt with text stopped because Kaggle did not give the access token to the kernel (`results/smoke_v7.json`). In float32, a T4 needs 32 s of compute for each second of film, almost all of it in V-JEPA 2 (`results/speed_v1.json`). `kaggle/tribe-predict` runs V-JEPA 2 in mixed precision, which needs 9 s. The first run gave predictions for 29 of the 34 labelled films (4,741 s), because the GPU time limit came before the 5 longest films. A second run added those 5 films (2,420 s, `results/predict_rest_v1.json`), and they are a separate held-out check. For one film, the relative error against float32 is 0.08% (`results/predict_v2.json`).
3. **Labels.** `tribe_ads.labels` labels each second of the 34 shortest films (`results/labels.parquet`). Face: the YuNet detector on 2 frames per second. Speech: the Silero voice activity detector, and the word times of the Whisper transcripts from archive.org. The two speech sources disagree in 21% of the seconds, most in a cartoon, a sing-along film and a car test film, so `speech_sure` marks the seconds where the two agree. An AI agent checked the face labels by eye on 300 random seconds; no person has checked the labels yet. See `results/label_check/`.
4. **Regions.** `tribe_ads.roi` takes the regions from the HCP-MMP1.0 atlas on fsaverage5 (`results/rois.json`). They were fixed before the first region mean was calculated. Face: the fusiform face complex (FFC). Speech: A5 and the four STS parcels (STSda, STSdp, STSva, STSvp). Controls: V1 and A1. The atlas gives group-average areas from anatomy and function. It is not a face or speech localiser. `tribe_ads.preds` averages the predictions over each region.
5. **Statistics.** `tribe_ads.analysis` was written before the first region mean of the full run was calculated. It calculates the AUC inside each film and takes a weighted mean over the films, so a baseline difference between films cannot change the result. The null shifts the response of each film in a circle by 10 s or more (1,000 times). The 95% intervals come from a bootstrap over films. There are two primary tests: the face region for faces, and the speech region for speech. The target is an AUC above 0.7 with p below 0.025. The speech tests use only the `speech_sure` seconds.

## Results

The values are TRIBE v2 predictions, not brain measurements.

- **Speech: the target is met.** The predicted response of the speech region separates seconds with and without speech (AUC 0.805). The primary auditory control A1 also carries speech information, but less (0.681).
- **Faces: the target is not met.** The predicted response of the face region is above the shift null (AUC 0.591), but it is below the target of 0.7.
- **The face result is not specific to the face region.** The speech region separates the face seconds at least as well (0.617). Overlap with speech does not explain this: the speech region also separates the face seconds when nobody speaks (see the exploratory tests).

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

![AUC of each region for each label, with the shift null](results/figures/auc.png)

![Predicted response of the face and speech regions in one film](results/figures/time_course.png)

The film in the second figure is the one with AUC values nearest to the overall values. It is not the best case.

### Held-out check: 5 more films

The 5 longest labelled films had no predictions when the primary result was calculated. They ran later, with the same labels, regions and test. The result is not pooled with the primary result.

| Label | Region | Test | AUC | 95% interval | Null 95% range | p | Films |
|---|---|---|---|---|---|---|---|
| face | face | primary | 0.546 | 0.460 to 0.632 | 0.417 to 0.577 | 0.126 | 5 |
| face | speech | control | 0.634 | 0.583 to 0.702 | 0.431 to 0.570 | 0.001 | 5 |
| face | visual control | control | 0.408 | 0.294 to 0.617 | 0.427 to 0.582 | 0.993 | 5 |
| face | auditory control | control | 0.491 | 0.440 to 0.620 | 0.442 to 0.567 | 0.634 | 5 |
| speech | speech | primary | 0.871 | 0.844 to 0.898 | 0.435 to 0.546 | 0.001 | 5 |
| speech | face | control | 0.459 | 0.399 to 0.518 | 0.439 to 0.564 | 0.915 | 5 |
| speech | visual control | control | 0.454 | 0.386 to 0.514 | 0.450 to 0.553 | 0.959 | 5 |
| speech | auditory control | control | 0.769 | 0.714 to 0.821 | 0.443 to 0.545 | 0.001 | 5 |

- **Speech agrees with the primary result.** The AUC is 0.871, and it is above 0.8 in each of the 5 films.
- **Faces do not meet the target here either.** The AUC of the face region is 0.546, which is inside the range of the shift null (p = 0.126). The speech region separates the face seconds better (0.634) in this set also.
- Five films are a small sample, and a bootstrap over 5 films gives only a rough interval. All 5 films are from 1935 to 1937, and two of them are parts of one Chevrolet newsreel series, so they are not a sample of all ads.

### Exploratory tests

These tests use the 29 films of the primary test. They were written after the primary result was known. They have no correction for the number of tests, and they do not change the primary result. All values are in `results/ablations.json`.

- **Overlap with speech does not explain the face result.** The speech region separates the face seconds in speech seconds (0.620) and in silent seconds (0.647). The data do not show a difference between the face region and the speech region for faces.
- **Large faces are possibly easier.** The AUC of the face region is 0.640 for large faces and 0.555 for small faces, but the interval of the difference includes zero. A face is large if its height is at least 13.6% of the frame, which is the median of the labelled faces.
- **No group of films meets the target for faces.** Without the two cartoons, the AUC is 0.618. The cartoons were selected after their AUC values were known. If one film is removed, the face AUC stays between 0.581 and 0.617, and the speech AUC stays between 0.796 and 0.817.
- **Colour has no clear effect.** The intervals of both differences between colour and black-and-white films include zero.
- **The left hemisphere is a little better** for both labels (by about 0.026).
- **The timing is correct for the speech region.** Its AUC is highest with no time shift. A1 is highest when its response is 1 to 2 s before the label. For faces, the curve is almost flat after 0 s.

| Label | Region | Seconds or films | AUC | 95% interval | Films |
|---|---|---|---|---|---|
| face | face | speech seconds | 0.601 | 0.549 to 0.667 | 24 |
| face | face | silent seconds | 0.638 | 0.561 to 0.719 | 22 |
| face | speech | speech seconds | 0.620 | 0.535 to 0.688 | 24 |
| face | speech | silent seconds | 0.647 | 0.577 to 0.734 | 22 |
| face | face | large faces | 0.640 | 0.586 to 0.697 | 21 |
| face | face | small faces | 0.555 | 0.463 to 0.652 | 24 |
| face | face | colour | 0.626 | 0.565 to 0.709 | 9 |
| face | face | black and white | 0.558 | 0.440 to 0.664 | 16 |
| face | face | no cartoons | 0.618 | 0.570 to 0.679 | 23 |
| speech | speech | colour | 0.837 | 0.770 to 0.893 | 8 |
| speech | speech | black and white | 0.786 | 0.735 to 0.836 | 20 |
| speech | speech | no cartoons | 0.817 | 0.780 to 0.852 | 27 |
| face | face | left hemisphere | 0.605 | 0.530 to 0.671 | 25 |
| face | face | right hemisphere | 0.579 | 0.513 to 0.641 | 25 |
| speech | speech | left hemisphere | 0.816 | 0.778 to 0.854 | 28 |
| speech | speech | right hemisphere | 0.790 | 0.740 to 0.836 | 28 |

| Label | Difference | AUC difference | 95% interval |
|---|---|---|---|
| face | face minus speech | -0.026 | -0.096 to +0.055 |
| face | face minus visual control | +0.127 | +0.062 to +0.184 |
| face | face minus auditory control | +0.081 | +0.011 to +0.150 |
| speech | speech minus face | +0.340 | +0.296 to +0.384 |
| speech | speech minus visual control | +0.378 | +0.329 to +0.420 |
| speech | speech minus auditory control | +0.124 | +0.064 to +0.178 |
| face | large faces minus small faces | +0.085 | -0.016 to +0.198 |
| face | face right minus face left | -0.025 | -0.038 to -0.014 |
| face | face colour minus face black and white | +0.068 | -0.056 to +0.215 |
| speech | speech right minus speech left | -0.026 | -0.045 to -0.013 |
| speech | speech colour minus speech black and white | +0.051 | -0.033 to +0.128 |

![AUC for time shifts of -5 to +5 seconds](results/figures/lags.png)

In this figure, each shift uses the same label seconds, without the first and last 5 s of each film. So the values at 0 s are a little different from the first table.

## Limits

- The circular-shift test is too permissive. With smooth random noise in place of the predictions, p is below 0.025 in 2.0% to 5.8% of the simulations (`results/null_check.json`). The largest AUC of the noise is 0.588. The face result (0.591) is only a little above it, so read its p value with care.
- The face labels have errors: precision 0.84 and recall 0.82 on 300 seconds that an AI agent checked by eye. Label errors usually move an AUC toward 0.5. No person has checked the speech labels by ear.
- The films are old American ads (1932 to 1970), and most are black and white. The result can be different for modern video.
- The held-out check has only 5 films, and it ran after the primary result was known.
- The regions are group-average atlas areas, not localisers of one person.
- The predictions have steps at each multiple of 100 s. The median step there is about 3 times as large as at other seconds in all four regions (`window_steps` in `results/ablations.json`). The probable cause is that the model starts a new window there. This project does not correct it.
- The runs use video and audio only, without the text input of TRIBE v2.

## Reproduce

```bash
uv sync
uv run pytest
uv run python -m tribe_ads.labels      # downloads 0.7 GB of films, then labels them
uv run python scripts/check_labels.py
uv run python -m tribe_ads.roi         # downloads the atlas, then writes results/rois.json
kaggle kernels push -p kaggle/tribe-predict --accelerator NvidiaTeslaT4  # set FIRST = 0 for all films
uv run python -m tribe_ads.preds <folder with the kernel output>
uv run python scripts/check_null.py    # is the null calibrated? (about 2 min on 4 cores)
uv run python -m tribe_ads.analysis    # writes results/auc.json
uv run python scripts/film_colour.py   # colour or black and white (needs the films)
uv run python -m tribe_ads.ablations   # writes results/ablations.json
uv run python scripts/held_out.py <folder with the output of the 5 films>  # kernel with FIRST = 29
uv run python scripts/results_table.py # prints the tables above, writes report/tables.tex
uv run python scripts/make_figures.py  # writes results/figures/
uv run python scripts/make_demo.py     # writes demo/data.js
latexmk -pdf -cd report/report.tex     # builds report/report.pdf
```

## How this was made

I chose the question, directed the work and reviewed the results. An AI research agent (Claude) wrote most of the code under my direction. Commits that it co-wrote carry a `Co-Authored-By` trailer.

Built by Arnav Rastogi, co-founder of Osmeris.

## Citation

To cite this project, see `CITATION.cff`. This project uses:

- d'Ascoli et al. (2026). A foundation model of vision, audition, and language for in-silico neuroscience (TRIBE v2). [arXiv:2605.04326](https://arxiv.org/abs/2605.04326)
- Assran et al. (2025). V-JEPA 2. [arXiv:2506.09985](https://arxiv.org/abs/2506.09985)
- Glasser et al. (2016). A multi-modal parcellation of human cerebral cortex. Nature 536, 171–178. [doi:10.1038/nature18933](https://doi.org/10.1038/nature18933)
- Kanwisher, McDermott and Chun (1997). The fusiform face area. Journal of Neuroscience 17(11), 4302–4311.
- Belin et al. (2000). Voice-selective areas in human auditory cortex. Nature 403, 309–312. [doi:10.1038/35002078](https://doi.org/10.1038/35002078)
- Wu, Peng and Yu (2023). YuNet: a tiny millisecond-level face detector. Machine Intelligence Research 20, 656–665. [doi:10.1007/s11633-023-1423-y](https://doi.org/10.1007/s11633-023-1423-y)
- [Silero VAD](https://github.com/snakers4/silero-vad) and the [Prelinger Archives](https://archive.org/details/prelinger).

## Licence

Code: Apache-2.0. Report and figures: CC BY 4.0.

### Licence of dependencies

- TRIBE v2 code and weights are CC BY-NC 4.0. Use this project for non-commercial research only.
- The TRIBE v2 text encoder uses Meta Llama 3.2 (gated; its own licence applies).
- YuNet (OpenCV Zoo) and Silero VAD are MIT. The scripts download the model files; this repo does not contain them.
- The HCP-MMP1.0 atlas (Glasser et al., 2016, https://doi.org/10.1038/nature18933) comes from WU-Minn HCP data. The HCP Open Access Data Use Terms apply to it. The script downloads it from OpenNeuro ds000248; this repo does not contain it.
- The Prelinger films are public domain (archive.org licence URL `publicdomain`).

# TRIBE v2 on public-domain ads: face and speech

[![52-brains week 01](https://img.shields.io/badge/52--brains-week%2001-6f42c1)](https://arc345.github.io/blog/category/52-brains/) ![status](https://img.shields.io/badge/status-work%20in%20progress-orange)

Part of [52-brains](https://arc345.github.io/blog/category/52-brains/): one open wellness and brain-AI project each week.

## Question

TRIBE v2 (Meta, 2026) predicts fMRI responses of the human cortex to video, audio and text. Do its predicted responses in face-selective and speech-selective cortex follow what is on screen in real advertising films?

The test: in public-domain Prelinger ads (archive.org), the predicted response of each region must separate seconds with faces from seconds without faces (and seconds with speech from seconds without speech). The target is an AUC above 0.7. A circular-shift control must stay near 0.5.

This is a validity check of a model. It makes no claim about persuasion, attention, liking or purchase. The maps are model predictions, not brain measurements.

## Method

1. **Stimuli.** `tribe_ads.catalog` reads the archive.org catalogue (collection `prelinger`, subject `advertising`) and keeps the public-domain items. On 2026-12-27 it found 99 items, and 89 of them have a runtime (46,237 s in total). The shortest films come first until the GPU budget is full. See `results/catalog.csv`.
2. **Predictions.** TRIBE v2 runs on a Kaggle GPU (`kaggle/`). Its output has one value for each second and each of the 20,484 vertices of the fsaverage5 cortex. The predictions lag the stimulus by 5 s.
3. **Labels.** A face detector and a voice activity detector label each second. A hand-labelled sample checks the detectors.
4. **Regions.** Face-selective and speech-selective regions, and an early visual control region, come from a published surface atlas on fsaverage5.
5. **Statistics.** AUC for each region and label, a circular-shift null, and bootstrap intervals over films.

## Results

## Limits

## Reproduce

```bash
uv sync
uv run pytest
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
- The Prelinger films are public domain (archive.org licence URL `publicdomain`).

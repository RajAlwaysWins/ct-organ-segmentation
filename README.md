# Outlining the Spleen in 3D CT Scans

The spleen usually sits in the upper left abdomen, but CT scans can cover different parts of the body, and nearby tissues can look similar. I wanted to see whether combining location and tissue appearance would give me a better outline than using a template.

I used 30 scans from TotalSegmentator, each paired with a reference mask showing where the spleen was marked. I compared an average outline built from the training scans with a model that decides, point by point in 3D, which parts of the scan belong to the spleen.

I tested both approaches on seven scans they hadn’t seen. Only four had a spleen marked in the reference, so I scored those four separately as well. That way I could see how well each method traced a marked spleen and how much the overall score changed when an empty prediction matched an empty reference.

[Interactive project page](https://rajalwayswins.github.io/ct-organ-segmentation/) · [Aggregate results](reports/metrics.json) · [Reproduce the study](#reproduce-the-study)

![Mean Dice scores for scans with a nonempty spleen reference](docs/results.png)

## Results

Seven scans were held out for testing. Four had a nonempty reference spleen mask. Dice measures overlap between a prediction and that reference, with 1 meaning an exact match. In the all-scans summary, two empty masks count as a match.

| Model | Mean Dice, spleen present (4 scans) | Mean Dice, all scans (7 scans) | Empty predictions on nonempty references |
| --- | ---: | ---: | ---: |
| Mean-shape atlas | 0.000 | 0.429 | 4 / 4 |
| 3D voxel classifier | 0.334 | 0.191 | 0 / 4 |

The atlas predicted no spleen on the test scans. It received full credit on the three empty references, which raised its all-scans average despite failing on every nonempty reference. The learned model produced a nonempty mask on all four scans with a nonempty reference, but its average overlap was low. Its median 95th-percentile surface distance was 233 mm on the four scans where both outlines were nonempty, indicating substantial misplaced predictions. Reference masks can be empty in this dataset, for example when the spleen is outside the scan’s field of view. An empty reference alone does not establish why.

## Data and evaluation

- **Scan selection.** Sample 30 CT/mask pairs from the specified TotalSegmentator v2.0.1 archive with a fixed seed. Keep the complete scans separate across 18 training, five validation, and seven test scans. This check uses scan IDs. The release metadata used in this benchmark does not establish a patient-level split.
- **Input representation.** Reorient volumes to standard axes, check image and mask alignment in physical space, and resample them to a common 48 × 48 × 72 grid. The model receives normalized location, CT intensity, smoothed local intensity, and a 3D image-gradient feature. The grid normalizes the field of view rather than registering organs to a common anatomical reference.
- **Models.** The baseline averages the training masks in normalized coordinates. The learned model uses histogram gradient boosting to classify voxels, with per-scan sampling during training to retain foreground examples. Select thresholds on validation scans and hold those thresholds fixed for the test.
- **Output.** The benchmark writes the 3D predicted masks into the scan’s canonical image grid as NIfTI files. Scores are computed on the coarser working grid. Surface distances use the physical spacing of that grid and are only computed when both masks are nonempty.
- **Scope.** This study covers a small subset and one organ. The coarse grid and variation in scan coverage constrain the result. The figures are aggregate, and neither CT images nor predicted masks are published.

## Reproduce the study

Install [uv](https://docs.astral.sh/uv/), then run the commands below. The downloader requests only the relevant parts of the official 23.6 GB archive and verifies each extracted member’s ZIP checksum.

```sh
uv sync --locked --python 3.12
uv run --locked python fetch_data.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 uv run --locked python benchmark.py
uv run --locked python build_site.py
```

The selected scans, masks, and local predictions are under the ignored `data/` directory. Predictions under `data/predictions/` can be opened alongside the corresponding CT scan in a NIfTI viewer.

Dataset citation: [Wasserthal, TotalSegmentator dataset v2.0.1](https://doi.org/10.5281/zenodo.10047292) and [the accompanying paper](https://doi.org/10.1148/ryai.230024).

## Related studies

Here I’m checking whether a model can put an outline in the right place. My other projects ask whether it can flag a moment in an EEG, classify a whole ECG, or predict a property of a molecule.

- [Blood–brain barrier prediction](https://rajalwayswins.github.io/blood-brain-barrier-prediction/)
- [EEG seizure detection](https://rajalwayswins.github.io/eeg-seizure-detection/)
- [ECG heart rhythm classification](https://rajalwayswins.github.io/ecg-heart-rhythm-classification/)

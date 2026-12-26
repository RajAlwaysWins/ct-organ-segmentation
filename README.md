# Outlining the Spleen in 3D CT Scans

A CT scan contains a stack of images. Segmentation identifies which points in that three-dimensional volume belong to an organ. This project trains a small model to outline the spleen and asks how the model compares with a simple average-shape baseline on scans it has not seen.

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

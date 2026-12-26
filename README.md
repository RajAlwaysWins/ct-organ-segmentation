# Outlining the Spleen in 3D CT Scans

A CT scan is made up of small three-dimensional units called voxels. Each voxel records an intensity related to the tissue in that location. The spleen occupies a region of the upper abdomen, so its location and the appearance of neighboring tissue can help identify it. Nearby tissues can have similar intensities, and the part of the body visible in the scan can vary, so either clue can be misleading on its own.

The research question is whether a model that combines position and local image appearance can produce a better spleen outline on unseen scans than an average outline learned from the training scans. The model makes a prediction at each voxel. The study also asks how the comparison changes when a scan has no spleen marked in its reference outline.

TotalSegmentator pairs CT volumes with aligned reference masks indicating which voxels belong to each annotated organ. This study uses 30 scans and the spleen masks. The CT intensities and positions supply the model inputs, and the training masks show it which voxels to predict. On seven held-out scans, reference masks let us measure how much the predicted regions overlap the annotated regions. Reporting scans with nonempty references separately shows how well the methods outline a visible, annotated spleen without giving credit for matching empty masks.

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

All four studies ask whether patterns learned from labeled data carry over to examples withheld from training. The held-out unit and the prediction differ because each study asks a different question. CT adds a spatial dimension: the model predicts a three-dimensional region, so the test checks where the outline lands.

- [Blood–brain barrier prediction](https://rajalwayswins.github.io/blood-brain-barrier-prediction/)
- [EEG seizure detection](https://rajalwayswins.github.io/eeg-seizure-detection/)
- [ECG heart rhythm classification](https://rajalwayswins.github.io/ecg-heart-rhythm-classification/)

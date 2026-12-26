"""Train an atlas baseline and a 3D voxel classifier for spleen segmentation."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier

GRID = (48, 48, 72)
COORDS = np.stack(
    np.meshgrid(*(np.linspace(0, 1, n, dtype=np.float32) for n in GRID), indexing="ij"),
    axis=-1,
)
DATA = Path("data")


def resize(values, target, order):
    out = ndi.zoom(values, [b / a for a, b in zip(values.shape, target)], order=order)
    if out.shape != target:
        raise ValueError("Unexpected resampled shape.")
    return out


def volume(path):
    image = nib.as_closest_canonical(nib.load(path / "ct.nii.gz"))
    manual = nib.as_closest_canonical(nib.load(path / "spleen.nii.gz"))
    corners = np.stack(
        np.meshgrid(*(np.array([0, n - 1]) for n in image.shape)), axis=-1
    )
    image_world = nib.affines.apply_affine(image.affine, corners)
    mask_world = nib.affines.apply_affine(manual.affine, corners)
    if (
        image.shape != manual.shape
        or np.max(np.linalg.norm(image_world - mask_world, axis=-1)) > 0.1
    ):
        raise ValueError("Image and mask have different physical grids.")
    raw = image.get_fdata(dtype=np.float32)
    target = resize(np.asanyarray(manual.dataobj) > 0, GRID, 0)
    intensity = resize(np.clip(raw, -300, 400), GRID, 1)
    local = ndi.gaussian_filter(intensity, 1)
    broad = ndi.gaussian_filter(intensity, 2)
    gradient = ndi.gaussian_gradient_magnitude(intensity, 1)
    x = np.concatenate(
        [COORDS, np.stack([intensity, local, broad, gradient], axis=-1)], axis=-1
    ).reshape(-1, 7)
    spacing = (
        np.asarray(nib.affines.voxel_sizes(image.affine))
        * (np.asarray(image.shape) - 1)
        / (np.asarray(GRID) - 1)
    )
    return x, target, image, spacing


def dice(mask, truth):
    totals = mask.sum() + truth.sum()
    return float(2 * np.count_nonzero(mask & truth) / totals) if totals else 1.0


def score(prediction, truth, spacing):
    result = {
        "dice": dice(prediction, truth),
        "target_present": bool(truth.any()),
        "predicted_present": bool(prediction.any()),
    }
    if prediction.any() and truth.any():
        p = prediction ^ ndi.binary_erosion(prediction)
        t = truth ^ ndi.binary_erosion(truth)
        distances = np.r_[
            ndi.distance_transform_edt(~t, sampling=spacing)[p],
            ndi.distance_transform_edt(~p, sampling=spacing)[t],
        ]
        result["surface95_mm"] = float(np.quantile(distances, 0.95))
    return result


def choose_threshold(examples):
    candidates = np.linspace(0.05, 0.95, 19)
    return float(
        max(
            candidates,
            key=lambda cutoff: np.mean(
                [
                    dice(probability >= cutoff, target)
                    for probability, target in examples
                ]
            ),
        )
    )


def run():
    samples = {
        part: sorted((DATA / part).glob("*/ct.nii.gz"))
        for part in ("train", "validation", "test")
    }
    if [len(v) for v in samples.values()] != [18, 5, 7]:
        raise ValueError("Run fetch_data.py to obtain the fixed 18/5/7 split.")
    if len({p.parent.name for paths in samples.values() for p in paths}) != 30:
        raise ValueError("A scan appears in more than one split.")
    rng = np.random.default_rng(42)
    features, masks, labels = [], [], []
    for file in samples["train"]:
        x, mask, _, _ = volume(file.parent)
        masks.append(mask)
        pos, neg = (np.flatnonzero(mask.ravel()), np.flatnonzero(~mask.ravel()))
        positive = rng.choice(pos, min(len(pos), 3500), replace=False)
        negative = rng.choice(neg, min(len(neg), 9500), replace=False)
        selected = np.r_[positive, negative]
        features.append(x[selected])
        labels.append(mask.ravel()[selected])
    model = HistGradientBoostingClassifier(max_iter=100, random_state=42)
    model.fit(np.concatenate(features), np.concatenate(labels))
    atlas = np.mean(masks, axis=0)
    methods = ("Mean-shape atlas", "3D voxel classifier")

    def probabilities(x):
        return (atlas, model.predict_proba(x)[:, 1].reshape(GRID))

    val = {name: [] for name in methods}
    for file in samples["validation"]:
        x, mask, _, _ = volume(file.parent)
        for name, probability in zip(methods, probabilities(x)):
            val[name].append((probability, mask))
    cutoffs = {name: choose_threshold(examples) for name, examples in val.items()}
    output = DATA / "predictions"
    output.mkdir(exist_ok=True)
    test = {name: [] for name in methods}
    for file in samples["test"]:
        x, mask, image, spacing = volume(file.parent)
        for name, probability in zip(methods, probabilities(x)):
            segmented = probability >= cutoffs[name]
            test[name].append(score(segmented, mask, spacing))
            if name == "3D voxel classifier":
                native = resize(segmented.astype(np.uint8), image.shape, 0)
                nib.save(
                    nib.Nifti1Image(native, image.affine),
                    output / (file.parent.name + "_spleen.nii.gz"),
                )
    results = []
    for name, rows in test.items():
        all_dice = [row["dice"] for row in rows]
        present = [row["dice"] for row in rows if row["target_present"]]
        distances = [row["surface95_mm"] for row in rows if "surface95_mm" in row]
        results.append(
            {
                "model": name,
                "threshold": cutoffs[name],
                "dice_mean": float(np.mean(all_dice)),
                "dice_min": min(all_dice),
                "dice_max": max(all_dice),
                "dice_present_mean": float(np.mean(present)),
                "target_present": len(present),
                "missed_present": sum(
                    row["target_present"] and not row["predicted_present"]
                    for row in rows
                ),
                "surface95_mm_median": float(np.median(distances))
                if distances
                else None,
                "surface95_scan_count": len(distances),
            }
        )
    report = {
        "split_sizes": {key: len(value) for key, value in samples.items()},
        "working_grid": list(GRID),
        "test_metrics": results,
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()

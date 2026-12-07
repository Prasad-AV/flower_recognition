"""
predict.py
Run inference on a single flower image using a saved model artifact.

Authoring notes:
  - Prasad : CLI interface, image/HOG loading, Keras weight loading & probability output
  - Nagha  : HOG+SVM bundle loading & Tier 3 model builder hooks (ConvNeXt, ViT, Vision Mamba)
"""

import os
import sys
import random
import argparse
import warnings
import traceback
import joblib

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import tensorflow as tf
from skimage import io as skio, transform as sktf, color as skcolor
from skimage.feature import hog

# prasad: keep seed fixed so any deterministic ops match all_models.py
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

# prasad: paths relative to src/ -> project root -> weights/
_src_dir = os.path.dirname(os.path.abspath(__file__))
_root_dir = os.path.dirname(_src_dir)
_weights_dir = os.path.join(_root_dir, "weights")

FLOWERS_CLS = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
IMG_SIZE = 100
IMG_SIZE_TL = 224

_TL_KEYS = {"vgg16", "resnet50", "inceptionv3", "convnext", "vit"}
_MAMBA_RES = 64


def _weight_path(file_name: str) -> str:
    return os.path.join(_weights_dir, file_name)


_WEIGHT_MAP = {
    "hog_svm": _weight_path("best_hog_svm.joblib"),
    "resnet18": _weight_path("best_resnet18.weights.h5"),
    "vgg16": _weight_path("best_vgg16.weights.h5"),
    "resnet50": _weight_path("best_resnet50.weights.h5"),
    "inceptionv3": _weight_path("best_inceptionv3.weights.h5"),
    "convnext": _weight_path("best_convnext.weights.h5"),
    "vit": _weight_path("best_vit.weights.h5"),
    "visionmamba": _weight_path("best_visionmamba.weights.h5"),
}


# [Prasad] Image & HOG feature helpers
def _prep_image(img_path: str, target_px: int) -> np.ndarray:
    arr = skio.imread(img_path)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    resized = sktf.resize(arr, (target_px, target_px), anti_aliasing=True).astype("float32")
    if resized.max() > 1.0:
        resized /= 255.0
    return resized


def _prep_hog_vec(
    img_path: str,
    img_px: int,
    n_orient: int,
    cell_px: tuple,
    block_cells: tuple,
) -> np.ndarray:
    arr = skio.imread(img_path)
    resized = sktf.resize(arr, (img_px, img_px), anti_aliasing=True)
    gray = skcolor.rgb2gray(resized)
    vec = hog(
        gray,
        orientations=n_orient,
        pixels_per_cell=cell_px,
        cells_per_block=block_cells,
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return vec.reshape(1, -1)


def predict(
    model_key: str,
    image_path: str,
    top_n: int = 5,
    weights_file: str | None = None,
) -> dict:
    w_path = weights_file or _WEIGHT_MAP.get(model_key)
    if w_path is None:
        raise ValueError(f"Unknown model key '{model_key}'. Choose from: {', '.join(_WEIGHT_MAP)}")
    if not os.path.exists(w_path):
        raise FileNotFoundError(
            f"Weights file not found: '{w_path}'\n"
            f"Train first using: python src/all_models.py train {model_key}"
        )
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: '{image_path}'")

    # [Nagha] Classical SVM path
    if model_key == "hog_svm":
        bundle = joblib.load(w_path); clf = bundle["model"]; clsList = bundle.get("classes", FLOWERS_CLS)
        featMat = _prep_hog_vec(image_path, img_px=bundle.get("img_size", 64), n_orient=bundle.get("orientations", 9), cell_px=bundle.get("pixels_per_cell", (8, 8)), block_cells=bundle.get("cells_per_block", (2, 2)))
        probs = clf.predict_proba(featMat)[0]

    # [Prasad & Nagha] Keras model inference path
    else:
        from all_models import (
            build_resnet18, build_vgg16, build_resnet50, build_inceptionv3,
            build_convnext, build_vit, build_vision_mamba,
        )
        modelBuilders = {"resnet18": build_resnet18, "vgg16": build_vgg16, "resnet50": build_resnet50, "inceptionv3": build_inceptionv3, "convnext": build_convnext, "vit": build_vit, "visionmamba": lambda: build_vision_mamba(img_size=_MAMBA_RES)}
        if model_key not in modelBuilders: raise ValueError(f"Unknown Keras model key: '{model_key}'")
        net = modelBuilders[model_key](); net.load_weights(w_path)
        inputRes = _MAMBA_RES if model_key == "visionmamba" else (IMG_SIZE_TL if model_key in _TL_KEYS else IMG_SIZE)
        sampleImg = _prep_image(image_path, inputRes); probs = net.predict(sampleImg[np.newaxis], verbose=0)[0]; clsList = FLOWERS_CLS

    ranked = sorted(zip(clsList, probs), key=lambda pair: pair[1], reverse=True)
    top_label, top_conf = ranked[0]

    sep = "-" * 50
    print(f"\n{sep}")
    print(f"  Image       : {os.path.basename(image_path)}")
    print(f"  Model       : {model_key}")
    print(f"  Prediction  : {top_label}   (confidence {top_conf * 100:.2f}%)")
    print(f"\n  Top-{top_n} class probabilities:")
    for rank_idx, (c_name, c_prob) in enumerate(ranked[:top_n], 1):
        tag = " <-- predicted" if rank_idx == 1 else ""
        print(f"    {rank_idx}.  {c_name:<12}  {c_prob * 100:6.2f}%{tag}")
    print(sep)

    return {
        "predicted_class": top_label,
        "confidence": float(top_conf),
        "probabilities": [(c_name, float(c_prob)) for c_name, c_prob in ranked],
    }


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run flower classification on an image using saved model weights.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/predict.py --model hog_svm --image sample.jpg
  python src/predict.py --model resnet18 --image sample.jpg
  python src/predict.py --model convnext --image sample.jpg --top 3
  python src/predict.py --model visionmamba --image sample.jpg
        """,
    )
    parser.add_argument("--model", required=True, choices=list(_WEIGHT_MAP), metavar="MODEL", help="Registered model key")
    parser.add_argument("--image", required=True, metavar="PATH", help="Path to input image")
    parser.add_argument("--top", type=int, default=5, metavar="N", help="Number of top classes to print")
    parser.add_argument("--weights", default=None, metavar="FILE", help="Optional custom weights file path")
    return parser


if __name__ == "__main__":
    parsed_args = _make_parser().parse_args()
    try:
        predict(
            parsed_args.model,
            parsed_args.image,
            top_n=parsed_args.top,
            weights_file=parsed_args.weights,
        )
        sys.exit(0)
    except FileNotFoundError as exc:
        print(f"\nERROR: {exc}\n")
        sys.exit(1)
    except Exception as exc:
        print(f"\nERROR: {exc}")
        traceback.print_exc()
        sys.exit(1)
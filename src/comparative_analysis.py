"""
comparative_analysis.py
comparisons, curves, ROC & gap plots, saliency & final model pick across all 8 models

Contributors:
  - Prasad : dataset check, HOG check, Tier 1 (resnet18) & Tier 2 (vgg16, resnet50, inceptionv3) + curves
  - Nagha  : Tier 3 models (convnext, vit, visionmamba), tables/charts, gap & ROC plots, saliency & summary
"""

from __future__ import annotations

import os
import json
import glob
import itertools
import argparse
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow.keras as keras

from sklearn.metrics import confusion_matrix, roc_curve, auc as sk_auc, roc_auc_score, recall_score
from sklearn.preprocessing import label_binarize
from skimage.feature import hog
from skimage import io as skio, transform as sktf, color as skcolor

from all_models import (
    SEED,
    FLOWERS_CLS, NB_CLASSES, IMG_SIZE, IMG_SIZE_TL, BATCH_SIZE,
    DATASET_PATH, WEIGHTS_DIR, DOCS_DIR,
    TRAIN_PATHS, VAL_PATHS, TEST_PATHS,
    TRAIN_LABELS, VAL_LABELS, TEST_LABELS,
    _read_image, _centre_crop,
    _Generator, _GeneratorTL,
    build_hog_svm,
    build_resnet18,
    build_vgg16, build_resnet50, build_inceptionv3,
    build_convnext,
    build_vit,
    build_vision_mamba,
    _train_keras,
    MODEL_REGISTRY, load_results, _print_comparison_table, plot_comparison,
    compute_grads,
)

_TL_NAMES = {"vgg16", "resnet50", "inceptionv3", "convnext", "vit"}


# =============================================================================
# 1. DATASET EXPLORATION & BASELINE CHECKS  [Prasad]
# =============================================================================

def plot_dataset_summary(save_dir: str = DOCS_DIR) -> None:
    """prasad: class image counts and one 100x100 sample crop per class"""
    cls_counts = {
        cls_name: len(glob.glob(os.path.join(DATASET_PATH, cls_name, "*.jpg")))
        for cls_name in FLOWERS_CLS
    }

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(cls_counts.keys(), cls_counts.values(), color="#3b82d4")
    ax.set_title("Images per Class")
    ax.set_ylabel("Count")
    for idx, (_, cnt) in enumerate(cls_counts.items()):
        ax.text(idx, cnt + 10, str(cnt), ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "class_distribution.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(FLOWERS_CLS), figsize=(15, 3))
    for ax, cls_name in zip(axes, FLOWERS_CLS):
        files = sorted(glob.glob(os.path.join(DATASET_PATH, cls_name, "*.jpg")))
        if files:
            patch = _centre_crop(_read_image(files[0]), IMG_SIZE)
            if patch is not None:
                ax.imshow(patch.astype("uint8") if patch.max() > 1 else patch)
        ax.set_title(cls_name)
        ax.axis("off")
    plt.suptitle("Sample per Class (100x100 Centre Crop)", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "class_samples.png"), dpi=150)
    plt.close(fig)
    print(f"Total dataset images (.jpg): {sum(cls_counts.values())}")


def plot_hog_sample(class_name: str = "rose", save_dir: str = DOCS_DIR) -> None:
    """prasad: 64x64 sample image next to its hog descriptor visualization"""
    sample_files = sorted(glob.glob(os.path.join(DATASET_PATH, class_name, "*.jpg")))
    if not sample_files:
        return
    raw_img = skio.imread(sample_files[0])
    resized_img = sktf.resize(raw_img, (64, 64), anti_aliasing=True)
    gray_img = skcolor.rgb2gray(resized_img)
    feat_vec, hog_vis = hog(
        gray_img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=True,
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
    ax1.imshow(resized_img)
    ax1.set_title("Resized Input (64x64)")
    ax1.axis("off")
    ax2.imshow(hog_vis, cmap="gray")
    ax2.set_title(f"HOG Descriptor ({len(feat_vec)} dims)")
    ax2.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "hog_descriptor_sample.png"), dpi=150)
    plt.close(fig)


# =============================================================================
# 2. TIER 0–2 TRAINING & CURVES  [Prasad]
# =============================================================================

def run_prasad_models(ablation: int | None = 200, epochs: int = 10, save_dir: str = DOCS_DIR) -> list[dict]:
    """prasad: tier 0 (hog_svm), tier 1 (resnet18), tier 2 (vgg16, resnet50, inceptionv3)"""
    hog_res = build_hog_svm(max_per_class=ablation or 200)

    keras.backend.clear_session()
    r18_res = _train_keras(
        build_resnet18(),
        "resnet18",
        epochs=epochs,
        max_per_class=ablation,
        use_tl_size=False,
    )

    tl_specs = [
        ("vgg16", build_vgg16, "VGG16"),
        ("resnet50", build_resnet50, "ResNet-50"),
        ("inceptionv3", build_inceptionv3, "InceptionV3"),
    ]
    tl_results = []
    for key, builder_fn, _ in tl_specs:
        keras.backend.clear_session()
        res = _train_keras(
            builder_fn(),
            key,
            epochs=epochs,
            max_per_class=ablation,
            use_tl_size=True,
        )
        tl_results.append(res)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, res, (_, _, title_lbl) in zip(axes, tl_results, tl_specs):
        hist = res["history"]
        ax.plot(hist.train_accs, label="train acc")
        ax.plot(hist.val_accs, label="val acc", linestyle="--")
        ax.set_title(title_lbl)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
    plt.suptitle("Tier 2 — Transfer Learning Accuracy Curves")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "tier2_curves.png"), dpi=150)
    plt.close(fig)

    return [hog_res, r18_res] + tl_results


# =============================================================================
# 3. TIER 3 BACKBONES  [Nagha]
# =============================================================================

def runNaghaModels(ablation: int | None = 200, epochs: int = 10, saveDir: str = DOCS_DIR) -> list[dict]:
    keras.backend.clear_session(); convnextRes = _train_keras(build_convnext(), "convnext", epochs=epochs, max_per_class=ablation, use_tl_size=True)
    keras.backend.clear_session()
    try: vitRes = _train_keras(build_vit(), "vit", epochs=epochs, max_per_class=ablation, use_tl_size=True)
    except ImportError as exc: print(f"ViT skipped: {exc}"); vitRes = {"name": "vit", "accuracy": float("nan"), "roc_auc": float("nan"), "train_time": 0.0}
    keras.backend.clear_session(); mambaRes = _train_keras(build_vision_mamba(img_size=64), "visionmamba", epochs=epochs, max_per_class=ablation, use_tl_size=False, img_size=64)
    sotaList = [convnextRes, vitRes, mambaRes]; sotaLabels = ["ConvNeXt-Small", "ViT-B/16", "Vision Mamba"]; fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, res, lbl in zip(axes, sotaList, sotaLabels):
        if "history" in res: hist = res["history"]; ax.plot(hist.train_accs, label="train acc"); ax.plot(hist.val_accs, label="val acc", linestyle="--")
        else: ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(lbl); ax.set_xlabel("Epoch"); ax.legend(fontsize=8)
    plt.suptitle("Tier 3 — Modern Architectures Accuracy Curves"); plt.tight_layout(); plt.savefig(os.path.join(saveDir, "tier3_curves.png"), dpi=150); plt.close(fig); return sotaList


# =============================================================================
# 4. DIAGNOSTICS, CHARTS & RECOMMENDATION  [Nagha]
# =============================================================================

def plotTimeVsAccuracy(results: list[dict], saveDir: str = DOCS_DIR) -> None:
    validRuns = [r for r in results if r.get("accuracy", 0) > 0 and not np.isnan(r.get("accuracy", float("nan")))]
    if not validRuns: return
    names = [r["name"] for r in validRuns]; accs = [r["accuracy"] * 100 for r in validRuns]; times = [r.get("train_time", 0.0) for r in validRuns]; fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(times, accs, c=range(len(validRuns)), cmap="tab10", s=120, zorder=3)
    for lbl, xVal, yVal in zip(names, times, accs): ax.annotate(lbl, (xVal, yVal), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("Training Time (seconds)"); ax.set_ylabel("Test Accuracy (%)"); ax.set_title("Test Accuracy vs Training Time"); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(saveDir, "accuracy_vs_time.png"), dpi=150); plt.close(fig)


def plotGeneralizationGap(modelKey: str = "visionmamba", saveDir: str = DOCS_DIR) -> None:
    histPath = os.path.join(WEIGHTS_DIR, f"history_{modelKey}.json")
    if not os.path.exists(histPath): print(f"Skipping gap plot: {histPath} not found."); return
    with open(histPath, "r") as fh: histData = json.load(fh)
    epochsArr = np.arange(1, len(histData["train_losses"]) + 1); trLoss = np.array(histData["train_losses"]); vaLoss = np.array(histData["val_losses"]); trAcc = np.array(histData["train_accs"]); vaAcc = np.array(histData["val_accs"]); bestEp = int(np.argmin(vaLoss)) + 1
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    axes[0].plot(epochsArr, trLoss, color="#3b82d4", label="train loss"); axes[0].plot(epochsArr, vaLoss, color="#e57373", linestyle="--", label="val loss"); axes[0].axvline(bestEp, color="grey", linestyle=":", label=f"best val_loss (ep {bestEp})"); axes[0].fill_between(epochsArr, trLoss, vaLoss, where=vaLoss > trLoss, color="#e57373", alpha=0.12); axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(epochsArr, trAcc * 100, color="#3b82d4", label="train acc"); axes[1].plot(epochsArr, vaAcc * 100, color="#e57373", linestyle="--", label="val acc"); axes[1].axvline(bestEp, color="grey", linestyle=":"); axes[1].fill_between(epochsArr, vaAcc * 100, trAcc * 100, where=trAcc > vaAcc, color="#e57373", alpha=0.12); axes[1].set_title("Accuracy (%)"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    axes[2].plot(epochsArr, (trAcc - vaAcc) * 100, color="#7c5cd8", label="train - val acc (pts)"); axes[2].plot(epochsArr, (vaLoss - trLoss) * 100, color="#d98a2b", label="(val - train loss) x 100"); axes[2].axhline(0, color="black", linewidth=0.6); axes[2].axvline(bestEp, color="grey", linestyle=":"); axes[2].set_title("Generalization Gap"); axes[2].set_xlabel("Epoch"); axes[2].legend()
    plt.suptitle(f"{modelKey}: Train vs Validation Gap", y=1.02); plt.tight_layout(); plt.savefig(os.path.join(saveDir, f"gap_{modelKey}.png"), dpi=150); plt.close(fig)


def plotRocAndConfusion(modelKey: str, saveDir: str = DOCS_DIR) -> None:
    if modelKey not in MODEL_REGISTRY or modelKey == "hog_svm": return
    weightsPath = os.path.join(WEIGHTS_DIR, f"best_{modelKey}.weights.h5")
    if not os.path.exists(weightsPath): print(f"Skipping ROC/confusion diagnostics: {weightsPath} not found."); return
    builderFn, buildKw, isTl, genSz, _ = MODEL_REGISTRY[modelKey]; keras.backend.clear_session(); net = builderFn(**buildKw); net.load_weights(weightsPath)
    genCls = _GeneratorTL if isTl else _Generator; genKw = {} if (isTl or genSz is None) else {"img_size": genSz}
    def evalSplit(paths, labels, limit=None):
        if limit and len(paths) > limit: stride = int(np.ceil(len(paths) / limit)); paths, labels = paths[::stride], labels[::stride]
        gen = genCls(paths, labels, batch_size=32, augment=False, shuffle=False, **genKw); xBatches, yBatches = zip(*(gen[i] for i in range(len(gen))))
        return np.concatenate(yBatches).argmax(1), net.predict(np.concatenate(xBatches), batch_size=32, verbose=0)
    yTr, pTr = evalSplit(TRAIN_PATHS, TRAIN_LABELS, limit=640); yVa, pVa = evalSplit(VAL_PATHS, VAL_LABELS); yTe, pTe = evalSplit(TEST_PATHS, TEST_LABELS)
    def macroAuc(yTrue, probs): return roc_auc_score(label_binarize(yTrue, classes=range(NB_CLASSES)), probs, average="macro", multi_class="ovr")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5)); yTestBin = label_binarize(yTe, classes=range(NB_CLASSES))
    for k, clsName in enumerate(FLOWERS_CLS): fpr, tpr, _ = roc_curve(yTestBin[:, k], pTe[:, k]); axes[0].plot(fpr, tpr, label=f"{clsName} (AUC {sk_auc(fpr, tpr):.3f})")
    axes[0].plot([0, 1], [0, 1], "k:", linewidth=0.8); axes[0].set_title(f"{modelKey}: Per-Class ROC (Test)"); axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate"); axes[0].legend(loc="lower right")
    fprGrid = np.linspace(0, 1, 200); splitSpecs = [((yTr, pTr), f"train ({len(yTr)})", "#3b82d4"), ((yVa, pVa), f"val ({len(yVa)})", "#d98a2b"), ((yTe, pTe), f"test ({len(yTe)})", "#e57373")]
    for (yArr, pArr), splitLbl, col in splitSpecs:
        yBin = label_binarize(yArr, classes=range(NB_CLASSES)); tprs = [np.interp(fprGrid, *roc_curve(yBin[:, k], pArr[:, k])[:2]) for k in range(NB_CLASSES)]
        axes[1].plot(fprGrid, np.mean(tprs, axis=0), color=col, label=f"{splitLbl} AUC {macroAuc(yArr, pArr):.3f}")
    axes[1].plot([0, 1], [0, 1], "k:", linewidth=0.8); axes[1].set_title("Macro-Average ROC by Split"); axes[1].set_xlabel("False Positive Rate"); axes[1].set_ylabel("True Positive Rate"); axes[1].legend(loc="lower right")
    splitNames = ["train", "val", "test"]; splitAccs = [(p.argmax(1) == y).mean() * 100 for y, p in [(yTr, pTr), (yVa, pVa), (yTe, pTe)]]; splitAucs = [macroAuc(y, p) for y, p in [(yTr, pTr), (yVa, pVa), (yTe, pTe)]]
    bars = axes[2].bar(splitNames, splitAccs, color=["#3b82d4", "#d98a2b", "#e57373"])
    for bar, accVal, aucVal in zip(bars, splitAccs, splitAucs): axes[2].text(bar.get_x() + bar.get_width() / 2, accVal + 1, f"{accVal:.1f}%\nAUC {aucVal:.3f}", ha="center")
    axes[2].set_ylim(0, 105); axes[2].set_ylabel("Accuracy (%)"); axes[2].set_title("Split Accuracy & Macro AUC"); plt.tight_layout(); plt.savefig(os.path.join(saveDir, f"roc_{modelKey}.png"), dpi=150); plt.close(fig)
    yTePred = pTe.argmax(1); cm = confusion_matrix(yTe, yTePred); macroRcl = recall_score(yTe, yTePred, average="macro", zero_division=0); perClsRcl = recall_score(yTe, yTePred, average=None, labels=list(range(NB_CLASSES)), zero_division=0)
    print(f"\n  [{modelKey}] Test Macro Recall : {macroRcl * 100:.2f}%")
    for clsName, rVal in zip(FLOWERS_CLS, perClsRcl): print(f"    {clsName:<12}: {rVal * 100:6.2f}%")
    figCm, axCm = plt.subplots(figsize=(7, 6)); im = axCm.imshow(cm, cmap="Blues"); axCm.set_xticks(range(NB_CLASSES)); axCm.set_xticklabels(FLOWERS_CLS, rotation=30, ha="right"); axCm.set_yticks(range(NB_CLASSES)); axCm.set_yticklabels(FLOWERS_CLS)
    for rIdx, cIdx in itertools.product(range(NB_CLASSES), range(NB_CLASSES)): axCm.text(cIdx, rIdx, cm[rIdx, cIdx], ha="center", va="center", color="white" if cm[rIdx, cIdx] > cm.max() / 2 else "black")
    axCm.set_xlabel("Predicted"); axCm.set_ylabel("True"); axCm.set_title(f"Confusion Matrix — {modelKey}"); plt.colorbar(im, ax=axCm); plt.tight_layout(); plt.savefig(os.path.join(saveDir, f"confusion_{modelKey}.png"), dpi=150); plt.close(figCm)
    roseFiles = sorted(glob.glob(os.path.join(DATASET_PATH, "rose", "*.jpg")))
    if roseFiles:
        cropSz = 64 if modelKey == "visionmamba" else (IMG_SIZE_TL if isTl else IMG_SIZE); cropSample = _centre_crop(_read_image(roseFiles[0]), cropSz)
        if cropSample is not None:
            normSample = cropSample.astype("float32") / 255.0; salMap = compute_grads(net, normSample, class_idx=None); figSal, (axIn, axSal) = plt.subplots(1, 2, figsize=(8, 4))
            axIn.imshow(normSample); axIn.set_title("Input Image"); axIn.axis("off"); axSal.imshow(salMap, cmap="hot"); axSal.set_title(f"Saliency Map ({modelKey})"); axSal.axis("off"); plt.tight_layout(); plt.savefig(os.path.join(saveDir, f"saliency_{modelKey}.png"), dpi=150); plt.close(figSal)


def printRecommendation(results: list[dict]) -> None:
    dlRuns = [r for r in results if r.get("name") not in ("HOG+SVM", "hog_svm") and r.get("accuracy", 0) > 0 and not np.isnan(r.get("accuracy", float("nan")))]
    if not dlRuns: print("No valid deep-learning results available for recommendation."); return
    topAcc = max(dlRuns, key=lambda r: r.get("accuracy", 0)); topEff = max(dlRuns, key=lambda r: r.get("accuracy", 0) / max(r.get("train_time", 1.0), 1.0))
    print("\n" + "=" * 60 + "\nMODEL SELECTION SUMMARY\n" + "=" * 60)
    print(f"Highest Accuracy   : {topAcc['name']} ({topAcc['accuracy']*100:.2f}%, AUC={topAcc.get('roc_auc', 0):.4f})")
    print(f"Best Speed/Acc     : {topEff['name']} ({topEff['accuracy']*100:.2f}%, {topEff.get('train_time', 0):.1f}s)\n" + "=" * 60 + "\n")


# =============================================================================
# 5. CLI ENTRY POINT  [Nagha]
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Comparative analysis and diagnostics for Flower Classification")
    parser.add_argument("--mode", choices=["cached", "full"], default="cached", help="'cached' reads results.json; 'full' runs all 8 models end-to-end")
    parser.add_argument("--ablation", type=int, default=200, help="Images per class when --mode full")
    parser.add_argument("--epochs", type=int, default=10, help="Max epochs per model when --mode full")
    parser.add_argument("--diag-model", default="visionmamba", choices=list(MODEL_REGISTRY), help="Model key for learning-curve gap, ROC, confusion matrix, and saliency plots")
    args = parser.parse_args(); plot_dataset_summary(); plot_hog_sample()
    if args.mode == "full": prasadRes = run_prasad_models(ablation=args.ablation, epochs=args.epochs); naghaRes = runNaghaModels(ablation=args.ablation, epochs=args.epochs); allResults = prasadRes + naghaRes
    else: cached = load_results(); allResults = [cached[k] for k in MODEL_REGISTRY if k in cached]
    if not allResults: print("No results found. Train models via all_models.py first or run with --mode full."); return
    _print_comparison_table(allResults); plot_comparison(allResults, save_path=os.path.join(DOCS_DIR, "comparison.png"))
    plotTimeVsAccuracy(allResults); plotGeneralizationGap(args.diag_model); plotRocAndConfusion(args.diag_model); printRecommendation(allResults)


if __name__ == "__main__":
    main()
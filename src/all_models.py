"""
all_models.py
Flower classification models & training/comparison utilities.

Contributors:
  - Prasad : dataset split, image generators, resnet18 scratch, vgg16/resnet50/inceptionv3, callbacks & saliency
  - Nagha  : hog+svm baseline, convnext-small, vit-b/16, vision mamba ssm, trainer/registry/cli
"""

from __future__ import annotations

import os
import json
import math
import glob
import random
import shutil
import time
import argparse
import warnings
import joblib

warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score
from skimage.feature import hog
from skimage import io as skio, transform as sktf, color

import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras import backend as K, optimizers, layers
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.applications import VGG16, ResNet50, InceptionV3, ConvNeXtSmall
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Activation, Dense, Flatten,
    Conv2D, MaxPooling2D, AveragePooling2D,
    Add, BatchNormalization,
)
from tensorflow.keras.regularizers import l2

# prasad: fix seeds early so split and weight init repeat consistently
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)


# =============================================================================
# 1. RESNET BUILDER  [Prasad]
# =============================================================================

_row_axis = 1
_col_axis = 2
_ch_axis = 3


def _sync_dim_order():
    global _row_axis, _col_axis, _ch_axis
    if K.image_data_format() == "channels_last":
        _row_axis = 1
        _col_axis = 2
        _ch_axis = 3
    else:
        _ch_axis = 1
        _row_axis = 2
        _col_axis = 3


def _bn_relu(x):
    x = BatchNormalization(axis=_ch_axis)(x)
    return Activation("relu")(x)


def _conv_bn_relu(**cfg):
    # first stem layer runs conv -> bn -> relu before pre-activation blocks
    def apply(x):
        x = Conv2D(
            filters=cfg["filters"],
            kernel_size=cfg["kernel_size"],
            strides=cfg.get("strides", (1, 1)),
            padding=cfg.get("padding", "same"),
            kernel_initializer=cfg.get("kernel_initializer", "he_normal"),
            kernel_regularizer=cfg.get("kernel_regularizer", l2(1e-4)),
        )(x)
        return _bn_relu(x)
    return apply


def _bn_relu_conv(**cfg):
    def apply(x):
        return Conv2D(
            filters=cfg["filters"],
            kernel_size=cfg["kernel_size"],
            strides=cfg.get("strides", (1, 1)),
            padding=cfg.get("padding", "same"),
            kernel_initializer=cfg.get("kernel_initializer", "he_normal"),
            kernel_regularizer=cfg.get("kernel_regularizer", l2(1e-4)),
        )(_bn_relu(x))
    return apply


def _shortcut(inp, residual):
    in_shape = K.int_shape(inp)
    res_shape = K.int_shape(residual)
    sw = int(round(in_shape[_row_axis] / res_shape[_row_axis]))
    sh = int(round(in_shape[_col_axis] / res_shape[_col_axis]))
    same_ch = in_shape[_ch_axis] == res_shape[_ch_axis]

    skip_path = inp
    if sw > 1 or sh > 1 or not same_ch:
        skip_path = Conv2D(
            filters=res_shape[_ch_axis],
            kernel_size=(1, 1),
            strides=(sw, sh),
            padding="valid",
            kernel_initializer="he_normal",
            kernel_regularizer=l2(1e-4),
        )(inp)
    return Add()([skip_path, residual])


def _residual_stage(block_fn, filters, repetitions, is_first_stage=False):
    def apply(x):
        for idx in range(repetitions):
            strides = (1, 1) if (idx != 0 or is_first_stage) else (2, 2)
            x = block_fn(
                filters=filters,
                init_strides=strides,
                is_first_block_of_first_layer=(is_first_stage and idx == 0),
            )(x)
        return x
    return apply


def _basic_block(filters, init_strides=(1, 1), is_first_block_of_first_layer=False):
    def apply(x):
        if is_first_block_of_first_layer:
            c1 = Conv2D(
                filters=filters,
                kernel_size=(3, 3),
                strides=init_strides,
                padding="same",
                kernel_initializer="he_normal",
                kernel_regularizer=l2(1e-4),
            )(x)
        else:
            c1 = _bn_relu_conv(filters=filters, kernel_size=(3, 3), strides=init_strides)(x)
        res = _bn_relu_conv(filters=filters, kernel_size=(3, 3))(c1)
        return _shortcut(x, res)
    return apply


def _bottleneck_block(filters, init_strides=(1, 1), is_first_block_of_first_layer=False):
    def apply(x):
        if is_first_block_of_first_layer:
            c1 = Conv2D(
                filters=filters,
                kernel_size=(1, 1),
                strides=init_strides,
                padding="same",
                kernel_initializer="he_normal",
                kernel_regularizer=l2(1e-4),
            )(x)
        else:
            c1 = _bn_relu_conv(filters=filters, kernel_size=(1, 1), strides=init_strides)(x)
        c3 = _bn_relu_conv(filters=filters, kernel_size=(3, 3))(c1)
        res = _bn_relu_conv(filters=filters * 4, kernel_size=(1, 1))(c3)
        return _shortcut(x, res)
    return apply


def _resolve_block(block_spec):
    if isinstance(block_spec, str):
        blocks = {"basic_block": _basic_block, "bottleneck": _bottleneck_block}
        if block_spec not in blocks:
            raise ValueError(f"Unknown block type '{block_spec}'. Choose from: {list(blocks)}")
        return blocks[block_spec]
    return block_spec


class ResnetBuilder:
    """Builder for ResNet-18/34/50/101/152 architectures."""

    @staticmethod
    def build(input_shape, num_outputs, block_fn, repetitions):
        _sync_dim_order()
        if len(input_shape) != 3:
            raise ValueError("input_shape must be a 3-tuple")

        if K.image_data_format() == "channels_last":
            if input_shape[0] < input_shape[1] and input_shape[0] < input_shape[2]:
                input_shape = (input_shape[1], input_shape[2], input_shape[0])

        block_fn_resolved = _resolve_block(block_fn)

        inputs = Input(shape=input_shape)
        x = _conv_bn_relu(filters=64, kernel_size=(7, 7), strides=(2, 2))(inputs)
        x = MaxPooling2D(pool_size=(3, 3), strides=(2, 2), padding="same")(x)

        stage_filters = 64
        for stage_idx, reps in enumerate(repetitions):
            x = _residual_stage(
                block_fn_resolved,
                filters=stage_filters,
                repetitions=reps,
                is_first_stage=(stage_idx == 0),
            )(x)
            stage_filters *= 2

        x = _bn_relu(x)
        feat_shape = K.int_shape(x)
        x = AveragePooling2D(
            pool_size=(feat_shape[_row_axis], feat_shape[_col_axis]),
            strides=(1, 1),
        )(x)
        x = Flatten()(x)
        outputs = Dense(num_outputs, kernel_initializer="he_normal", activation="softmax")(x)
        return Model(inputs=inputs, outputs=outputs)

    @staticmethod
    def build_resnet_18(input_shape, num_outputs):
        return ResnetBuilder.build(input_shape, num_outputs, _basic_block, [2, 2, 2, 2])

    @staticmethod
    def build_resnet_34(input_shape, num_outputs):
        return ResnetBuilder.build(input_shape, num_outputs, _basic_block, [3, 4, 6, 3])

    @staticmethod
    def build_resnet_50(input_shape, num_outputs):
        return ResnetBuilder.build(input_shape, num_outputs, _bottleneck_block, [3, 4, 6, 3])

    @staticmethod
    def build_resnet_101(input_shape, num_outputs):
        return ResnetBuilder.build(input_shape, num_outputs, _bottleneck_block, [3, 4, 23, 3])

    @staticmethod
    def build_resnet_152(input_shape, num_outputs):
        return ResnetBuilder.build(input_shape, num_outputs, _bottleneck_block, [3, 8, 36, 3])


# =============================================================================
# 2. DATA SPLIT & GENERATORS  [Prasad]
# =============================================================================

_src_dir = os.path.dirname(os.path.abspath(__file__))
_rootDir = os.path.dirname(_src_dir)
DATASET_PATH = os.path.join(_rootDir, "flowers")
WEIGHTS_DIR = os.path.join(_rootDir, "weights")
DOCS_DIR = os.path.join(_rootDir, "docs")
os.makedirs(WEIGHTS_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

DATA_DIR = DATASET_PATH
FLOWERS_CLS = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
CLASSES = FLOWERS_CLS
NB_CLASSES = len(FLOWERS_CLS)
IMG_SIZE = 100
IMG_SIZE_TL = 224
BATCH_SIZE = 32

_IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def _load_split(flowers_cls=FLOWERS_CLS, ablation=None):
    # deterministic 70% train / 15% val / 15% test split per flower class
    tr_paths, va_paths, te_paths = [], [], []
    tr_labels, va_labels, te_labels = [], [], []

    for cls_idx, cls_name in enumerate(flowers_cls):
        img_files = sorted(glob.glob(os.path.join(DATASET_PATH, cls_name, "*")))
        img_files = [p for p in img_files if p.lower().endswith(_IMG_EXTS)]
        if ablation:
            img_files = img_files[:ablation]

        total = len(img_files)
        tr_cut = int(total * 0.70)
        va_cut = int(total * 0.85)

        tr_paths += img_files[:tr_cut]
        tr_labels += [cls_idx] * tr_cut
        va_paths += img_files[tr_cut:va_cut]
        va_labels += [cls_idx] * (va_cut - tr_cut)
        te_paths += img_files[va_cut:]
        te_labels += [cls_idx] * (total - va_cut)

    return tr_paths, va_paths, te_paths, tr_labels, va_labels, te_labels


def _read_image(path, size=None, as_gray=False):
    raw = skio.imread(path)
    if raw.ndim == 2:
        raw = np.stack([raw] * 3, axis=-1)
    if raw.shape[2] == 4:
        raw = raw[:, :, :3]
    if as_gray:
        raw = color.rgb2gray(raw)
    if size:
        raw = sktf.resize(raw, (size, size), anti_aliasing=True)
    return raw


def _centre_crop(img, crop=100):
    h, w = img.shape[:2]
    if h < crop or w < crop:
        return None
    top = int(h / 2) - crop // 2
    left = int(w / 2) - crop // 2
    return img[top:top + crop, left:left + crop]


(TRAIN_PATHS, VAL_PATHS, TEST_PATHS, TRAIN_LABELS, VAL_LABELS, TEST_LABELS) = _load_split()


class _Generator(keras.utils.Sequence):
    RESIZE_SHORT = True

    def __init__(
        self,
        paths,
        labels,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        augment=False,
        shuffle=True,
        max_per_class=None,
    ):
        if max_per_class is not None:
            per_cls_count = {}
            kept_paths, kept_labels = [], []
            for p, lbl in zip(paths, labels):
                per_cls_count.setdefault(lbl, 0)
                if per_cls_count[lbl] < max_per_class:
                    kept_paths.append(p)
                    kept_labels.append(lbl)
                    per_cls_count[lbl] += 1
            paths, labels = kept_paths, kept_labels

        self.paths = paths
        self.labels = labels
        self.img_size = img_size
        self.batch_size = batch_size
        self.augment = augment
        self.shuffle = shuffle
        self.indexes = np.arange(len(paths))
        if shuffle:
            np.random.shuffle(self.indexes)

    def __len__(self):
        return max(1, int(np.floor(len(self.paths) / self.batch_size)))

    def __getitem__(self, idx):
        batch_idxs = self.indexes[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_x, batch_y = [], []

        for k in batch_idxs:
            img = _read_image(self.paths[k])
            if self.RESIZE_SHORT:
                h, w = img.shape[:2]
                scale = self.img_size / min(h, w)
                resized = sktf.resize(
                    img,
                    (max(self.img_size, round(h * scale)), max(self.img_size, round(w * scale))),
                    anti_aliasing=True,
                )
                patch = _centre_crop(resized, self.img_size).astype("float32")
            else:
                patch = _centre_crop(img, self.img_size)
                if patch is None:
                    continue
                patch = patch.astype("float32") / 255.0

            if self.augment:
                if np.random.rand() > 0.5:
                    patch = np.fliplr(patch)
                patch = np.clip(patch * np.random.uniform(0.8, 1.2), 0.0, 1.0)

            batch_x.append(patch)
            batch_y.append(self.labels[k])

        if not batch_x:
            batch_x = np.zeros((1, self.img_size, self.img_size, 3), dtype="float32")
            batch_y = [0]

        return (
            np.array(batch_x, dtype="float32"),
            keras.utils.to_categorical(batch_y, num_classes=NB_CLASSES),
        )

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)


class _GeneratorTL(_Generator):
    RESIZE_SHORT = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, img_size=IMG_SIZE_TL, **kwargs)


# =============================================================================
# 3. TIER 0 – HOG + SVM BASELINE  [Nagha]
# =============================================================================

def build_hog_svm(max_per_class: int | None = None, img_size: int = 64, orientations: int = 9, pixels_per_cell: tuple = (8, 8), cells_per_block: tuple = (2, 2), C: float = 10.0, gamma: str = "scale") -> dict:
    print("\n--- HOG + SVM ------------------------------------------")
    def extractHogBatch(pathList, labelList):
        seenPerClass = {}; feats, targets = [], []
        for p, lbl in zip(pathList, labelList):
            if max_per_class is not None:
                seenPerClass.setdefault(lbl, 0)
                if seenPerClass[lbl] >= max_per_class: continue
                seenPerClass[lbl] += 1
            try:
                im = skio.imread(p); im = sktf.resize(im, (img_size, img_size), anti_aliasing=True); grayIm = color.rgb2gray(im)
                vec = hog(grayIm, orientations=orientations, pixels_per_cell=pixels_per_cell, cells_per_block=cells_per_block, block_norm="L2-Hys", feature_vector=True)
                feats.append(vec); targets.append(lbl)
            except Exception: pass
        return np.array(feats, dtype="float32"), np.array(targets)
    tStart = time.time(); xTrain, yTrain = extractHogBatch(TRAIN_PATHS, TRAIN_LABELS); xTest, yTest = extractHogBatch(TEST_PATHS, TEST_LABELS)
    print(f"  Train features : {xTrain.shape}  ({xTrain.shape[1]} dims/image)"); print(f"  Test  features : {xTest.shape}")
    svmClf = SVC(kernel="rbf", C=C, gamma=gamma, probability=True, random_state=SEED); svmClf.fit(xTrain, yTrain); runSecs = time.time() - tStart
    yPred = svmClf.predict(xTest); yProb = svmClf.predict_proba(xTest)
    acc = accuracy_score(yTest, yPred); rec = recall_score(yTest, yPred, average="macro", zero_division=0)
    try: auc = roc_auc_score(keras.utils.to_categorical(yTest, NB_CLASSES), yProb, multi_class="ovr", average="macro")
    except Exception: auc = float("nan")
    print(f"  Train time : {runSecs:.1f}s\n  Test  Acc  : {acc * 100:.2f}%\n  Recall     : {rec * 100:.2f}%\n  ROC-AUC    : {auc:.4f}")
    outPath = os.path.join(WEIGHTS_DIR, "best_hog_svm.joblib")
    joblib.dump({"model": svmClf, "img_size": img_size, "orientations": orientations, "pixels_per_cell": pixels_per_cell, "cells_per_block": cells_per_block, "classes": FLOWERS_CLS}, outPath)
    print(f"  Saved      : {outPath}")
    return {"model": svmClf, "accuracy": acc, "recall": rec, "roc_auc": auc, "name": "HOG+SVM", "train_time": runSecs, "save_path": outPath}


# =============================================================================
# 4. TIER 1 – RESNET-18 FROM SCRATCH  [Prasad]
# =============================================================================

def build_resnet18(num_classes: int = NB_CLASSES) -> keras.Model:
    net = ResnetBuilder.build_resnet_18(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        num_outputs=num_classes,
    )
    net.compile(
        optimizer=optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return net


# =============================================================================
# 5. TIER 2 – TRANSFER LEARNING (VGG16, RESNET-50, INCEPTIONV3)  [Prasad]
# =============================================================================

def _attach_head(backbone: keras.Model, num_classes: int = NB_CLASSES) -> keras.Model:
    x = layers.GlobalAveragePooling2D()(backbone.output)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return Model(inputs=backbone.input, outputs=out)


def build_vgg16(num_classes: int = NB_CLASSES) -> keras.Model:
    base = VGG16(weights="imagenet", include_top=False, input_shape=(IMG_SIZE_TL, IMG_SIZE_TL, 3))
    base.trainable = False
    net = _attach_head(base, num_classes)
    net.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return net


def build_resnet50(num_classes: int = NB_CLASSES) -> keras.Model:
    base = ResNet50(weights="imagenet", include_top=False, input_shape=(IMG_SIZE_TL, IMG_SIZE_TL, 3))
    base.trainable = False
    net = _attach_head(base, num_classes)
    net.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return net


def build_inceptionv3(num_classes: int = NB_CLASSES) -> keras.Model:
    base = InceptionV3(weights="imagenet", include_top=False, input_shape=(IMG_SIZE_TL, IMG_SIZE_TL, 3))
    base.trainable = False
    net = _attach_head(base, num_classes)
    net.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return net


# =============================================================================
# 6. TIER 3a – CONVNEXT-SMALL  [Nagha]
# =============================================================================

def build_convnext(num_classes: int = NB_CLASSES) -> keras.Model:
    base = ConvNeXtSmall(weights="imagenet", include_top=False, input_shape=(IMG_SIZE_TL, IMG_SIZE_TL, 3)); base.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output); x = layers.LayerNormalization(epsilon=1e-6)(x); x = layers.Dense(256, activation="gelu")(x); x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    net = Model(inputs=base.input, outputs=out); net.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
    return net


# =============================================================================
# 7. TIER 3b – VIT-B/16 (HUGGINGFACE)  [Nagha]
# =============================================================================

def build_vit(num_classes: int = NB_CLASSES) -> keras.Model:
    try: from transformers import TFViTModel, ViTConfig  # type: ignore
    except ImportError as exc: raise ImportError("HuggingFace `transformers` is required for ViT.\nInstall with: pip install \"transformers>=4.40.0,<5.0.0\" tf-keras") from exc
    try: backbone = TFViTModel.from_pretrained("google/vit-base-patch16-224")
    except Exception: backbone = TFViTModel(ViTConfig())
    backbone.trainable = False; hiddenDim = backbone.config.hidden_size
    class _VitClassifier(keras.Model):
        def __init__(self, hfBackbone, nClasses, **kw):
            super().__init__(**kw); self._hfBackbone = hfBackbone; self._nClasses = nClasses
            self.ln = layers.LayerNormalization(epsilon=1e-6); self.fc = layers.Dense(256, activation="gelu"); self.drop = layers.Dropout(0.3); self.head = layers.Dense(nClasses, activation="softmax")
        @property
        def output_shape(self): return (None, self._nClasses)
        def call(self, x, training=False):
            # nagha: py_function keeps TFViTModel out of symbolic tracing
            def runBackbone(xBatch):
                xNchw = tf.transpose(xBatch, [0, 3, 1, 2]); out = self._hfBackbone(xNchw, training=False); return out.last_hidden_state[:, 0, :]
            clsTok = tf.py_function(runBackbone, [x], tf.float32); clsTok.set_shape((None, hiddenDim))
            h = self.ln(clsTok, training=training); h = self.fc(h, training=training); h = self.drop(h, training=training); return self.head(h, training=training)
    net = _VitClassifier(backbone, num_classes, name="ViT_B16"); net(tf.zeros((1, IMG_SIZE_TL, IMG_SIZE_TL, 3)), training=False)
    net.compile(optimizer=optimizers.Adam(learning_rate=1e-4), loss="categorical_crossentropy", metrics=["accuracy"]); return net


# =============================================================================
# 8. TIER 3c – VISION MAMBA (BIDIRECTIONAL SSM)  [Nagha]
# =============================================================================

class SSMLayer(layers.Layer):
    def __init__(self, d_model: int = 64, d_state: int = 16, **kwargs): super().__init__(**kwargs); self.d_model = d_model; self.d_state = d_state
    def build(self, input_shape):
        dModel, dState = self.d_model, self.d_state
        self.proj_B = layers.Dense(dState, use_bias=False, name="proj_B"); self.proj_C = layers.Dense(dState, use_bias=False, name="proj_C"); self.proj_dt = layers.Dense(dModel, use_bias=True, name="proj_dt")
        self.log_A = self.add_weight(name="log_A", shape=(dModel, dState), initializer=tf.keras.initializers.Constant(np.log(np.tile(np.arange(1, dState + 1, dtype="float32"), (dModel, 1)))), trainable=True)
        self.proj_out = layers.Dense(dModel, use_bias=False, name="proj_out"); super().build(input_shape)
    def call(self, u, training=False):
        bsz = tf.shape(u)[0]; dModel, dState = self.d_model, self.d_state
        bProj = self.proj_B(u); cProj = self.proj_C(u); dtVal = tf.nn.softplus(self.proj_dt(u)); aMat = -tf.exp(self.log_A)
        dtSeq = tf.transpose(dtVal, [1, 0, 2]); uSeq = tf.transpose(u, [1, 0, 2]); bSeq = tf.transpose(bProj, [1, 0, 2]); cSeq = tf.transpose(cProj, [1, 0, 2])
        seqLen = tf.shape(uSeq)[0]; hInit = tf.zeros((bsz, dModel, dState), dtype=u.dtype); outTa = tf.TensorArray(dtype=u.dtype, size=seqLen, dynamic_size=False)
        def stepFn(stepIdx, state, ta):
            dtStep = dtSeq[stepIdx][:, :, None]; aDisc = tf.exp(dtStep * aMat[None]); buStep = dtStep * bSeq[stepIdx][:, None, :] * uSeq[stepIdx][:, :, None]
            nextState = aDisc * state + buStep; yStep = tf.reduce_sum(nextState * cSeq[stepIdx][:, None, :], -1); return stepIdx + 1, nextState, ta.write(stepIdx, yStep)
        _, _, outTa = tf.while_loop(cond=lambda stepIdx, state, ta: stepIdx < seqLen, body=stepFn, loop_vars=(tf.constant(0), hInit, outTa))
        return self.proj_out(tf.transpose(outTa.stack(), [1, 0, 2]))
    def get_config(self): cfg = super().get_config(); cfg.update({"d_model": self.d_model, "d_state": self.d_state}); return cfg


class BidirectionalSSMBlock(layers.Layer):
    def __init__(self, d_model: int = 64, d_state: int = 16, **kwargs): super().__init__(**kwargs); self.d_model = d_model; self.d_state = d_state
    def build(self, input_shape):
        dModel = self.d_model
        self.norm = layers.LayerNormalization(epsilon=1e-6); self.ssm_fwd = SSMLayer(dModel, self.d_state, name="ssm_fwd"); self.ssm_bwd = SSMLayer(dModel, self.d_state, name="ssm_bwd")
        self.conv1d = layers.DepthwiseConv2D(kernel_size=(1, 3), padding="same", activation="silu" if hasattr(tf.nn, "silu") else "swish")
        self.proj_expand = layers.Dense(dModel * 2, activation="gelu"); self.proj_reduce = layers.Dense(dModel); super().build(input_shape)
    def call(self, x, training=False):
        skip = x; xNorm = self.norm(x); expanded = self.proj_expand(xNorm); exp4d = tf.squeeze(self.conv1d(tf.expand_dims(expanded, 1)), 1)
        ssmIn, gateRaw = tf.split(expanded, 2, axis=-1); gateMask = tf.nn.sigmoid(gateRaw)
        fwdOut = self.ssm_fwd(ssmIn, training=training); bwdOut = tf.reverse(self.ssm_bwd(tf.reverse(ssmIn, axis=[1]), training=training), axis=[1])
        return skip + self.proj_reduce((fwdOut + bwdOut) * 0.5 * gateMask)
    def get_config(self): cfg = super().get_config(); cfg.update({"d_model": self.d_model, "d_state": self.d_state}); return cfg


def build_vision_mamba(num_classes: int = NB_CLASSES, img_size: int = 64, patch_size: int = 8, d_model: int = 64, d_state: int = 16, num_layers: int = 4) -> keras.Model:
    nPatches = (img_size // patch_size) ** 2; inp = Input(shape=(img_size, img_size, 3), name="pixel_input")
    x = layers.Reshape((nPatches, d_model), name="to_sequence")(layers.Conv2D(d_model, kernel_size=patch_size, strides=patch_size, padding="valid", name="patch_embed")(inp))
    class _ClsTokenPrepender(layers.Layer):
        def build(self, input_shape): self.cls_token = self.add_weight(name="cls_token", shape=(1, 1, d_model), initializer="zeros", trainable=True)
        def call(self, seq): return tf.concat([tf.broadcast_to(self.cls_token, (tf.shape(seq)[0], 1, d_model)), seq], axis=1)
    x = _ClsTokenPrepender(name="cls_token_layer")(x) + layers.Embedding(input_dim=nPatches + 1, output_dim=d_model, name="pos_embedding")(tf.range(0, nPatches + 1, 1))
    for blkIdx in range(num_layers): x = BidirectionalSSMBlock(d_model=d_model, d_state=d_state, name=f"mamba_block_{blkIdx}")(x)
    out = layers.Dense(num_classes, activation="softmax", name="classifier")(layers.LayerNormalization(epsilon=1e-6, name="final_norm")(x[:, 0, :]))
    net = keras.Model(inputs=inp, outputs=out, name="VisionMamba"); net.compile(optimizer=optimizers.Adam(learning_rate=1e-3), loss="categorical_crossentropy", metrics=["accuracy"]); return net


# =============================================================================
# 9. CALLBACKS & GRADIENTS  [Prasad]
# =============================================================================

class LossHistory(keras.callbacks.Callback):
    _FIELDS = ("train_losses", "val_losses", "train_accs", "val_accs")

    def __init__(self, path=None, append=False, warm=False):
        super().__init__()
        self.path = path
        self.append = append
        self.warm = warm
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self.train_accs: list[float] = []
        self.val_accs: list[float] = []
        self._offset = 0

    def on_train_begin(self, logs=None):
        for field in self._FIELDS:
            setattr(self, field, [])
        self._offset = 0
        if self.path and self.append and os.path.exists(self.path):
            with open(self.path, "r") as fh:
                saved = json.load(fh)
            for field in self._FIELDS:
                setattr(self, field, list(saved.get(field, [])))
            if self.warm:
                self._offset = len(self.train_losses)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        pos = self._offset + epoch
        metrics = (
            logs.get("loss", float("nan")),
            logs.get("val_loss", float("nan")),
            logs.get("accuracy", float("nan")),
            logs.get("val_accuracy", float("nan")),
        )
        for field, val in zip(self._FIELDS, metrics):
            series = getattr(self, field)
            del series[pos:]
            series.append(val)
        if self.path:
            with open(self.path, "w") as fh:
                json.dump({f: getattr(self, f) for f in self._FIELDS}, fh)

    def plot(self, title: str = "Training Curves") -> None:
        fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))
        ax_loss.plot(self.train_losses, label="train loss", color="#3b82d4")
        ax_loss.plot(self.val_losses, label="val loss", color="#e57373", linestyle="--")
        ax_loss.set_title(f"{title} — Loss")
        ax_loss.set_xlabel("Epoch")
        ax_loss.legend()

        ax_acc.plot(self.train_accs, label="train acc", color="#3b82d4")
        ax_acc.plot(self.val_accs, label="val acc", color="#e57373", linestyle="--")
        ax_acc.set_title(f"{title} — Accuracy")
        ax_acc.set_xlabel("Epoch")
        ax_acc.legend()

        plt.tight_layout()
        plt.show()


class DecayLR(keras.callbacks.Callback):
    def __init__(self, initial_lr: float = 0.01, drop_every: int = 10, factor: float = 0.1):
        super().__init__()
        self.initial_lr = initial_lr
        self.drop_every = drop_every
        self.factor = factor

    def on_epoch_begin(self, epoch, logs=None):
        sched_lr = float(self.initial_lr * (self.factor ** (epoch // self.drop_every)))
        self.model.optimizer.learning_rate = sched_lr
        if epoch % self.drop_every == 0 and epoch > 0:
            print(f"  [DecayLR] epoch {epoch}: LR -> {sched_lr:.2e}")


class ROCAUCCallback(keras.callbacks.Callback):
    def __init__(self, val_generator):
        super().__init__()
        self.val_gen = val_generator
        self.aucs: list[float] = []

    def on_epoch_end(self, epoch, logs=None):
        y_true_list, y_prob_list = [], []
        for idx in range(len(self.val_gen)):
            xb, yb = self.val_gen[idx]
            y_true_list.append(yb)
            y_prob_list.append(self.model.predict(xb, verbose=0))
        y_true = np.concatenate(y_true_list)
        y_prob = np.concatenate(y_prob_list)
        try:
            auc_val = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        except Exception:
            auc_val = float("nan")
        self.aucs.append(auc_val)
        if logs is not None:
            logs["val_roc_auc"] = auc_val
        print(f"  val_roc_auc: {auc_val:.4f}")


def compute_grads(
    model: keras.Model,
    img_array: np.ndarray,
    class_idx: int | None = None,
) -> np.ndarray:
    inp_var = tf.Variable(img_array[np.newaxis].astype("float32"))
    with tf.GradientTape() as tape:
        preds = model(inp_var, training=False)
        target_idx = int(tf.argmax(preds[0])) if class_idx is None else class_idx
        score = preds[0, target_idx]
    grads = tape.gradient(score, inp_var)
    sal = tf.reduce_max(tf.abs(grads[0]), axis=-1)
    lo, hi = tf.reduce_min(sal), tf.reduce_max(sal)
    sal = (sal - lo) / (hi - lo + 1e-8)
    return sal.numpy()


# =============================================================================
# 10. TRAINING LOOP, REGISTRY & COMPARISON  [Nagha]
# =============================================================================

class _HeadOnlyEarlyStopping(keras.callbacks.Callback):
    def __init__(self, monitor="val_loss", patience=5, verbose=1):
        super().__init__(); self.monitor = monitor; self.patience = patience; self.verbose = verbose
        self._bestLoss = np.inf; self._staleEpochs = 0; self._bestHeadWeights: list | None = None
    def on_epoch_end(self, epoch, logs=None):
        curVal = (logs or {}).get(self.monitor, np.inf)
        if curVal < self._bestLoss: self._bestLoss = curVal; self._staleEpochs = 0; self._bestHeadWeights = [w.numpy() for w in self.model.trainable_weights]
        else:
            self._staleEpochs += 1
            if self._staleEpochs >= self.patience:
                self.model.stop_training = True
                if self.verbose: print(f"\nEpoch {epoch + 1}: early stopping")
                self._restoreHead()
    def on_train_end(self, logs=None):
        if self._bestHeadWeights is not None: self._restoreHead()
    def _restoreHead(self):
        if self._bestHeadWeights is None: return
        for w, savedVal in zip(self.model.trainable_weights, self._bestHeadWeights): w.assign(savedVal)
        if self.verbose: print(f"  Restored best head weights (val_loss={self._bestLoss:.4f})")


def _train_keras(model: keras.Model, name: str, epochs: int = 20, max_per_class: int | None = None, use_tl_size: bool = False, img_size: int | None = None, resume: bool = True, steps_per_epoch: int | None = None, warm_start: bool = False, lr: float | None = None) -> dict:
    print(f"\n--- {name} {'-' * max(4, 44 - len(name))}")
    if use_tl_size: genCls = _GeneratorTL; genKwargs = {}
    else: genCls = _Generator; genKwargs = {"img_size": img_size} if img_size is not None else {}
    trainGen = genCls(TRAIN_PATHS, TRAIN_LABELS, batch_size=32, augment=True, shuffle=True, max_per_class=max_per_class, **genKwargs)
    valGen = genCls(VAL_PATHS, VAL_LABELS, batch_size=32, augment=False, shuffle=False, max_per_class=max_per_class, **genKwargs)
    testGen = genCls(TEST_PATHS, TEST_LABELS, batch_size=32, augment=False, shuffle=False, max_per_class=None, **genKwargs)
    safeTag = name.replace(" ", "_").replace("/", ""); backupDir = os.path.join(WEIGHTS_DIR, f".ckpt_{safeTag}")
    if warm_start: resume = False
    if not resume and os.path.exists(backupDir): shutil.rmtree(backupDir); print(f"  Cleared backup : {backupDir}  (resume=False)")
    esPatience = 5 if use_tl_size else 10; histFile = os.path.join(WEIGHTS_DIR, f"history_{safeTag}.json"); hadBackup = os.path.exists(backupDir)
    if not warm_start and not (resume and hadBackup) and os.path.exists(histFile): os.remove(histFile)
    histCb = LossHistory(path=histFile, append=True, warm=warm_start); ckptFile = os.path.join(WEIGHTS_DIR, f"best_{safeTag}.weights.h5")
    esCb = _HeadOnlyEarlyStopping(monitor="val_loss", patience=esPatience, verbose=1); ckptThresh = None
    if warm_start:
        if not os.path.exists(ckptFile): raise FileNotFoundError(f"--continue needs {ckptFile}; train first.")
        model.load_weights(ckptFile); baseValLoss = float(model.evaluate(valGen, verbose=0)[0])
        esCb._bestLoss = baseValLoss; esCb._bestHeadWeights = [w.numpy() for w in model.trainable_weights]; ckptThresh = baseValLoss
        print(f"  Warm start    : loaded {os.path.basename(ckptFile)}  (val_loss={baseValLoss:.4f})")
    if lr is not None: model.optimizer.learning_rate.assign(lr); print(f"  Learning rate : {lr:g}")
    fitCallbacks = [histCb, keras.callbacks.BackupAndRestore(backup_dir=backupDir), esCb, ModelCheckpoint(ckptFile, monitor="val_loss", save_best_only=True, save_weights_only=True, verbose=0, initial_value_threshold=ckptThresh)]
    if not use_tl_size: fitCallbacks.append(ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1))
    t0 = time.time(); model.fit(trainGen, validation_data=valGen, epochs=epochs, steps_per_epoch=steps_per_epoch, callbacks=fitCallbacks, verbose=1); elapsed = time.time() - t0
    xTestBatches, yTestBatches = [], []
    for idx in range(len(testGen)): xb, yb = testGen[idx]; xTestBatches.append(xb); yTestBatches.append(yb)
    xTestAll = np.concatenate(xTestBatches, axis=0); yTestAll = np.concatenate(yTestBatches, axis=0); probsAll = model.predict(xTestAll, batch_size=32, verbose=0)
    yTrueCls = yTestAll.argmax(axis=1); yPredCls = probsAll.argmax(axis=1)
    acc = accuracy_score(yTrueCls, yPredCls); rec = recall_score(yTrueCls, yPredCls, average="macro", zero_division=0)
    try:
        presentClasses = np.unique(yTrueCls)
        if len(presentClasses) < NB_CLASSES: raise ValueError(f"Only {len(presentClasses)}/{NB_CLASSES} classes in test set")
        auc = roc_auc_score(yTestAll, probsAll, multi_class="ovr", average="macro")
    except Exception: auc = float("nan")
    print(f"  Train time : {elapsed:.1f}s\n  Test  Acc  : {acc * 100:.2f}%\n  Recall     : {rec * 100:.2f}%\n  ROC-AUC    : {auc:.4f}")
    return {"model": model, "accuracy": acc, "recall": rec, "roc_auc": auc, "history": histCb, "name": name, "train_time": elapsed}


MODEL_REGISTRY: dict = {
    "hog_svm":     (build_hog_svm,      {},               False, None, 0),
    "resnet18":    (build_resnet18,     {},               False, None, 20),
    "vgg16":       (build_vgg16,        {},               True,  None, 15),
    "resnet50":    (build_resnet50,     {},               True,  None, 15),
    "inceptionv3": (build_inceptionv3,  {},               True,  None, 12),
    "convnext":    (build_convnext,     {},               True,  None, 10),
    "vit":         (build_vit,          {},               True,  None, 8),
    "visionmamba": (build_vision_mamba, {"img_size": 64}, False, 64,   20),
}

RESULTS_FILE = os.path.join(_rootDir, "results.json")


def _sanitizeNum(val): return None if (isinstance(val, float) and (math.isnan(val) or math.isinf(val))) else val


def save_result(key: str, r: dict) -> None:
    cache: dict = {}
    if os.path.exists(RESULTS_FILE):
        try:
            with open(RESULTS_FILE, "r") as fh: cache = json.load(fh)
        except Exception: cache = {}
    safeKey = key.replace(" ", "_").replace("/", "")
    cache[key] = {"name": r.get("name", key), "accuracy": _sanitizeNum(r.get("accuracy", 0.0)), "recall": _sanitizeNum(r.get("recall", float("nan"))), "roc_auc": _sanitizeNum(r.get("roc_auc", float("nan"))), "train_time": _sanitizeNum(r.get("train_time", 0.0)), "weights": r.get("save_path", os.path.join(WEIGHTS_DIR, f"best_{safeKey}.weights.h5"))}
    with open(RESULTS_FILE, "w") as fh: json.dump(cache, fh, indent=2)
    print(f"  Cached     : {RESULTS_FILE}  (key={key!r})")


def load_results() -> dict:
    if not os.path.exists(RESULTS_FILE): return {}
    try:
        with open(RESULTS_FILE, "r") as fh: raw = json.load(fh)
        for rec in raw.values():
            for fld in ("accuracy", "recall", "roc_auc", "train_time"):
                if fld in rec and rec[fld] is None: rec[fld] = float("nan")
        return raw
    except Exception: return {}


def run_comparison(retrain: bool = False) -> list[dict]:
    cache = load_results(); collected = []; print()
    trainedKeys = [k for k in MODEL_REGISTRY if k in cache]; untrainedKeys = [k for k in MODEL_REGISTRY if k not in cache]
    for key in trainedKeys:
        rec = cache[key]; aucVal = rec["roc_auc"]; aucStr = "N/A" if (aucVal != aucVal) else f"{aucVal:.4f}"
        rclVal = rec.get("recall", float("nan")); rclStr = "N/A" if (rclVal != rclVal) else f"{rclVal * 100:.1f}%"
        print(f"  [TRAINED]     {key:<14}  acc={rec['accuracy'] * 100:.1f}%  rcl={rclStr}  auc={aucStr}  time={rec['train_time']:.1f}s")
        collected.append(rec)
    for key in untrainedKeys: print(f"  [NOT TRAINED] {key:<14}  run: python all_models.py train {key}")
    if not collected:
        print("\n  No trained models found in results.json.\n  Train at least one model first:\n    python all_models.py train resnet18 --epochs 20"); return collected
    _print_comparison_table(collected); return collected


def _print_comparison_table(results: list[dict]) -> None:
    hdr = f"{'Model':<18} {'Accuracy':>10} {'Recall':>10} {'ROC-AUC':>10} {'Time(s)':>10}"; rule = "-" * len(hdr)
    print(f"\n{rule}\n{hdr}\n{rule}")
    for rec in results:
        acc = rec.get("accuracy", float("nan")); rcl = rec.get("recall", float("nan")); auc = rec.get("roc_auc", float("nan")); dur = rec.get("train_time", 0.0)
        skipped = rec.get("accuracy", 0.0) == 0.0 and "model" not in rec
        accStr = "    N/A   " if skipped else f"{acc * 100:>9.2f}%"
        rclStr = "    N/A   " if (skipped or (isinstance(rcl, float) and rcl != rcl)) else f"{rcl * 100:>9.2f}%"
        aucStr = "       N/A" if (skipped or (isinstance(auc, float) and auc != auc)) else f"{auc:>10.4f}"
        durStr = "        --" if skipped else f"{dur:>9.1f}s"
        print(f"{rec['name']:<18} {accStr} {rclStr} {aucStr} {durStr}")
    print(rule)


def plot_comparison(results: list[dict], save_path: str | None = None) -> None:
    labels = [rec["name"] for rec in results]; accBars = [rec.get("accuracy", 0) * 100 for rec in results]; aucBars = [rec.get("roc_auc", 0) * 100 for rec in results]
    xPos = np.arange(len(labels)); barW = 0.35; fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(xPos - barW / 2, accBars, barW, label="Test Accuracy (%)", color="#3b82d4"); ax.bar(xPos + barW / 2, aucBars, barW, label="ROC-AUC x 100", color="#7c5cd8")
    ax.set_xticks(xPos); ax.set_xticklabels(labels, rotation=25, ha="right"); ax.set_ylim(0, 105); ax.set_ylabel("Score"); ax.set_title("Flower Classification — Model Comparison"); ax.legend()
    ax.axhline(y=100, color="gray", linestyle="--", linewidth=0.8, alpha=0.5); plt.tight_layout()
    outFile = save_path or os.path.join(DOCS_DIR, "comparison.png"); plt.savefig(outFile, dpi=150); plt.show(); print(f"  Saved -> {outFile}")


# =============================================================================
# 11. CLI & ENTRY POINTS  [Nagha]
# =============================================================================

def train_resnet18(epochs: int | None = None, max_per_class: int | None = None) -> dict: return train_model("resnet18", epochs=epochs, max_per_class=max_per_class)


def train_model(key: str, epochs: int | None = None, max_per_class: int | None = None, resume: bool = True, steps_per_epoch: int | None = None, warm_start: bool = False, lr: float | None = None) -> dict:
    if key not in MODEL_REGISTRY: raise ValueError(f"Unknown model '{key}'. Available: {', '.join(MODEL_REGISTRY)}")
    builder, buildKwargs, isTl, genSz, defEpochs = MODEL_REGISTRY[key]; effEpochs = epochs if epochs is not None else defEpochs
    if key == "hog_svm": res = builder(max_per_class=max_per_class, **buildKwargs); res.setdefault("train_time", 0.0)
    else:
        mdl = builder(**buildKwargs)
        res = _train_keras(mdl, key, epochs=effEpochs, max_per_class=max_per_class, use_tl_size=isTl, img_size=genSz, resume=resume, steps_per_epoch=steps_per_epoch, warm_start=warm_start, lr=lr)
    save_result(key, res); return res


def train_all(epochs: int | None = None, ablation: int | None = None, resume: bool = True, steps_per_epoch: int | None = None) -> list[dict]:
    allRes = []
    for key, (builder, buildKwargs, isTl, genSz, defEpochs) in MODEL_REGISTRY.items():
        effEpochs = epochs if epochs is not None else defEpochs
        try:
            if key == "hog_svm": res = builder(max_per_class=ablation, **buildKwargs)
            else:
                mdl = builder(**buildKwargs)
                res = _train_keras(mdl, key, epochs=effEpochs, max_per_class=ablation, use_tl_size=isTl, img_size=genSz, resume=resume, steps_per_epoch=steps_per_epoch)
            save_result(key, res); allRes.append(res)
        except Exception as exc: print(f"  [SKIP] {key} failed: {exc}"); allRes.append({"name": key, "accuracy": 0.0, "roc_auc": float("nan"), "train_time": 0.0})
    _print_comparison_table(allRes); return allRes


def _build_arg_parser() -> argparse.ArgumentParser:
    modelNames = ", ".join(MODEL_REGISTRY)
    parser = argparse.ArgumentParser(description="Flower Classification — train a model or view comparison results", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=f"""
Available models: {modelNames}

Examples:
  python all_models.py train resnet18 --epochs 20
  python all_models.py list
  python all_models.py compare
  python all_models.py trainall --ablation 5 --epochs 3
        """)
    subs = parser.add_subparsers(dest="command", required=True); subs.add_parser("list", help="Print registered models and cache status")
    trCmd = subs.add_parser("train", help="Train a single registered model")
    trCmd.add_argument("model", choices=list(MODEL_REGISTRY), metavar="MODEL", help=f"One of: {modelNames}")
    trCmd.add_argument("--epochs", type=int, default=None, help="Max epochs"); trCmd.add_argument("--ablation", type=int, default=None, metavar="N", help="Max images per class"); trCmd.add_argument("--steps", type=int, default=None, metavar="N", help="Steps per epoch")
    trCmd.add_argument("--continue", dest="warm_start", action="store_true", default=False, help="Continue from saved best weights")
    trCmd.add_argument("--lr", type=float, default=None, metavar="LR", help="Override optimizer learning rate"); trCmd.add_argument("--restart", action="store_true", default=False, help="Ignore backup checkpoint and start fresh")
    taCmd = subs.add_parser("trainall", help="Train all models in sequence")
    taCmd.add_argument("--epochs", type=int, default=None, help="Max epochs per model"); taCmd.add_argument("--ablation", type=int, default=None, metavar="N", help="Max images per class"); taCmd.add_argument("--steps", type=int, default=None, metavar="N", help="Steps per epoch"); taCmd.add_argument("--restart", action="store_true", default=False, help="Ignore backup checkpoints")
    subs.add_parser("compare", help="Print table and plot from cached results.json"); return parser


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cliParser = _build_arg_parser(); cliArgs = cliParser.parse_args()
    if cliArgs.command == "list":
        print("\nRegistered models:\n")
        modelDesc = {"hog_svm": "Tier 0  — HOG + RBF-SVM baseline", "resnet18": "Tier 1  — ResNet-18 from scratch (SGD)", "vgg16": "Tier 2  — VGG-16 (ImageNet)", "resnet50": "Tier 2  — ResNet-50 (ImageNet)", "inceptionv3": "Tier 2  — InceptionV3 (ImageNet)", "convnext": "Tier 3a — ConvNeXt-Small (AdamW)", "vit": "Tier 3b — ViT-B/16 (HuggingFace)", "visionmamba": "Tier 3c — Vision Mamba (custom SSM)"}
        cached = load_results(); print(f"  {'Model':<14}  {'Status':<22}  Notes"); print(f"  {'-' * 14}  {'-' * 22}  {'-' * 36}")
        for key in MODEL_REGISTRY:
            if key in cached:
                rec = cached[key]; aucVal = rec["roc_auc"]; aucStr = "N/A" if (aucVal != aucVal) else f"{aucVal:.4f}"
                status = f"TRAINED  {rec['accuracy'] * 100:.1f}% / {aucStr}"
            else: status = "not trained yet"
            print(f"  {key:<14}  {status:<22}  {modelDesc.get(key, '')}")
        print()
    elif cliArgs.command == "train":
        out = train_model(cliArgs.model, epochs=cliArgs.epochs, max_per_class=cliArgs.ablation, resume=not cliArgs.restart, steps_per_epoch=cliArgs.steps, warm_start=cliArgs.warm_start, lr=cliArgs.lr)
        rclVal = out.get("recall", float("nan")); rclStr = "N/A" if (isinstance(rclVal, float) and rclVal != rclVal) else f"{rclVal * 100:.2f}%"
        aucVal = out["roc_auc"]; aucStr = "N/A" if (isinstance(aucVal, float) and aucVal != aucVal) else f"{aucVal:.4f}"
        print(f"\n{'-' * 50}\n  Model      : {out.get('name', cliArgs.model)}\n  Accuracy   : {out['accuracy'] * 100:.2f}%\n  Recall     : {rclStr}\n  ROC-AUC    : {aucStr}")
        if "train_time" in out: print(f"  Train time : {out['train_time']:.1f}s")
        print(f"{'-' * 50}\n")
    elif cliArgs.command == "trainall":
        allOut = train_all(epochs=cliArgs.epochs, ablation=cliArgs.ablation, resume=not cliArgs.restart, steps_per_epoch=cliArgs.steps); plot_comparison(allOut)
    elif cliArgs.command == "compare":
        compOut = run_comparison()
        if compOut: plot_comparison(compOut)
# ════════════════════════════════════════════════════════════════════════════
#  Configuración del experimento (CFG)
#  Librerías y el diccionario CFG con todos los hiperparámetros.
#
#  Este archivo se ejecuta en el espacio de nombres del notebook o script que lo
#  carga (ver shark_kd.preparar): por eso usa CFG, DEVICE, FOLDS… sin importarlos.
# ════════════════════════════════════════════════════════════════════════════

import os
import copy, json, time, math, random, warnings, re, shutil, gc, io, contextlib
from pathlib import Path
from collections import defaultdict, OrderedDict, Counter
from itertools import combinations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision.models.detection import (
    MaskRCNN, maskrcnn_resnet50_fpn, maskrcnn_resnet50_fpn_v2,
    MaskRCNN_ResNet50_FPN_Weights, MaskRCNN_ResNet50_FPN_V2_Weights,
)
from torchvision.models.detection.backbone_utils import BackboneWithFPN, resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool
from torchvision.ops import roi_align, box_iou
import torchvision.transforms.functional as TF

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import pycocotools.mask as mask_util

import cv2
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

warnings.filterwarnings("ignore")


# ══════════════════════════════ CONFIGURACIÓN ══════════════════════════════
CFG = {
    # ── Reproducibilidad ────────────────────────────────────────────────────
    "deterministic": False,      # True = kernels deterministas (más lento y más memoria)
    "seed":          0,          # semilla ÚNICA del experimento (init, orden de batches, bootstrap)

    # ── Datos en Roboflow (una versión numerada = datos fijos y citables) ───
    "roboflow": {
        "workspace": "brandons-workspace-jo5df",
        "pool": {"project": "tiburones-lzy5l", "version": 1, "dir": "rf_pool"},   # 7 videos: CV
        "test": {"project": "test-tiburones",  "version": 1, "dir": "rf_test"},   # video aparte: test
        "format": "coco-segmentation",
    },

    # ── Rutas ───────────────────────────────────────────────────────────────
    "raw_dirs":   ["rf_pool"],                  # POOL: entrenamiento + validación cruzada
    "master_dir": "dataset_master",             # TODO el dataset unificado (imágenes + COCO)
    "output_dir": "outputs",

    # ── TEST: video(s) aparte que ningún modelo ve hasta la evaluación final ─
    "holdout": {"dirs": ["rf_test"]},

    # ── Datos ───────────────────────────────────────────────────────────────
    "num_classes": 2,            # 0 = fondo, 1 = tiburón
    "image_size":  640,
    "batch_size":  8,            # H200: 8 es holgado y hace utilizable la normalización por lote
    "num_workers": 4,

    # ── Validación cruzada: UN VIDEO POR GRUPO (leave-one-video-out) ────────
    "n_folds":       7,          # = nº de videos del pool. val = video k, train = los demás
    "group_by":      "video",    # la unidad que evita la fuga es el video completo
    "cv_min_images": 5,          # videos con menos imágenes se EXCLUYEN (frames sueltos sin origen)

    # ── Profesores ──────────────────────────────────────────────────────────
    "teacher_names":    ["r50v1", "r50v2", "r101", "x101", "convnext_t", "swin_t"],
    "include_ensemble": False,   # True → profesor extra: ensamble de los 3 mejores en VALIDACIÓN
    "teacher_per_fold": True,    # True  = un afinado por grupo: el profesor NO ve el video de
                                 #         validación del estudiante (sin fuga en validación)
                                 # False = un afinado sobre todo el pool (más barato, pero el
                                 #         profesor ya vio el video de validación)
    "teacher_checkpoint": "last",# "last" = pesos de la ÚLTIMA época (receta fija; el video de
                                 #          validación no interviene en la elección del profesor)
                                 # "best" = mejor época según ese mismo video (sesgo leve)
    "teacher_phases": [          # misma receta de fine-tuning para TODOS los profesores
        {"name": "P1-cabeza", "epochs":  5, "freeze_backbone": True,  "optim": "sgd",
         "lr": 1e-3, "warmup": 0, "momentum": 0.9},
        {"name": "P2-completo", "epochs": 35, "freeze_backbone": False, "optim": "adamw",
         "lr": 5e-5, "warmup": 1},
    ],
    "teacher_weight_decay": 1e-4,

    # ── Estudiantes (DESDE CERO: solo arquitectura, sin pesos pre-entrenados) ─
    "student_names":  ["mbv3", "r18", "strip_m", "pi_t"],   # 2 de referencia + 2 propios (sección 4.0)
    "student_scratch": True,     # True = weights=None + GroupNorm (BatchNorm no sirve desde cero)
    "student_norm":    "groupnorm",
    "include_control": True,     # True → cada estudiante se entrena también SIN profesor
                                 # (misma receta, sin pérdida de destilación): es la referencia
                                 # que permite decir si la destilación aporta algo
    "student_phases": [          # una sola fase: no hay backbone pre-entrenado que congelar
        {"name": "scratch", "epochs": 100, "freeze_backbone": False, "optim": "adamw",
         "lr": 3e-4, "warmup": 5},
    ],
    "student_weight_decay": 0.01,
    "lr_min_ratio":  0.01,       # coseno hasta lr·0.01
    "gradient_clip": 5.0,

    # ── Early stopping ──────────────────────────────────────────────────────
    # DESACTIVADO a propósito: la época de cada arquitectura se elige a posteriori con la
    # media de los grupos, así que todas las corridas deben completar las mismas épocas.
    "early_stop": {
        "enabled":   False,         # ← False = las 100 épocas siempre se completan
        "monitor":   "mask_AP50",   # métrica de validación que define "el mejor" checkpoint
        "mode":      "max",
        "patience":  15,            # solo se usa si enabled=True
        "min_delta": 0.001,
        "restore_best": True,       # fallback: quedarse con el mejor modelo de validación
    },

    # ── Checkpoints y reanudación ───────────────────────────────────────────
    "checkpoint": {
        "every_epochs": 1,   # cada cuántas épocas se reescribe last.pth (reanudación)
        "save_best":    True,# best.pth = mejor época de validación de cada corrida de estudiante
        "keep_topk":    0,   # 0 = no se guardan pesos por época (solo métricas)
    },

    # ── Inferencia / NMS (idéntico para profesores y estudiantes) ───────────
    "nms": {
        "score_thresh":       0.05,  # bajo: el AP se calcula sobre el ranking completo
        "nms_thresh":         0.4,   # NMS estándar por IoU
        "detections_per_img": 50,
        "ios_thresh":         0.6,   # supresión de FRAGMENTOS: intersección / área menor
        "prf_thresh":         0.5,   # threshold para P/R/F1/mIoU durante el entrenamiento
    },

    # ── Destilación (idéntica en todas las combinaciones con profesor) ──────
    "kd": {
        "feat":        "pkd",        # None | "mse" | "pkd"
        "feat_weight": 1.0,
        "feat_levels": ("0", "1", "2", "3"),
        "out_mask":    True,         # máscaras suaves del profesor (BCE)
        "out_cls":     True,         # logits de clase (KL con temperatura)
        "out_weight":  1.0,
        "temperature": 2.0,
        "teacher_score_thresh": 0.5, # ROIs del profesor usadas para destilar
        "match_gt_iou":         0.5, # ...y que además coincidan con una anotación real
        "balance":     True,         # escala cada término KD a la magnitud de la task loss (EMA)
    },

    # ── Selección (SOLO validación; el test no interviene) ──────────────────
    "selection": {
        "metric":     "mask_AP50",   # métrica de validación que decide todo
        "epoch_rule": "best_mean",   # época de cada arquitectura:
                                     #   "best_mean"  : la de mejor MEDIA entre los 7 videos
                                     #   "best_single": la del mejor grupo aislado (más ruidosa)
        "test":       "friedman_holm",
                                     # prueba que decide qué arquitecturas "no se distinguen" del pivote:
                                     #   "friedman_holm": rangos por video (Friedman) + comparación de cada
                                     #                    arquitectura contra el pivote, corrección de Holm
                                     #   "wilcoxon"     : rangos con signo, pareada por video
                                     #   "ttest_paired" : t pareada sobre las diferencias por video
                                     #   "mannwhitney"  : U de dos muestras (NO pareada; la del protocolo v5)
                                     # Las cuatro se calculan y se reportan siempre; esta opción solo
                                     # decide cuál marca la columna "se distingue".
        "alpha":      0.05,
        "correction": "holm",
        "final_rule": "pivot",       # qué arquitectura se entrena como modelo final:
                                     #   "pivot"    : la de mejor media de validación
                                     #   "parsimony": la más liviana entre las que no se distinguen
                                     #                del pivote (desempate: mejor media)
    },

    # ── Modelo final y evaluación ÚNICA en test ─────────────────────────────
    "final": {
        "references": ["teacher", "control", "ligero"],  # modelos que también se evalúan en test
                                               # (declarados de antemano; no participan en la selección):
                                               #   "teacher": el profesor del ganador, afinado con el pool
                                               #   "control": el mismo estudiante sin destilación
                                               #   "ligero" : la arquitectura con MENOS PARÁMETROS entre
                                               #              las que no se distinguen del pivote (elegida
                                               #              en validación; se reporta junto al final)
        "bootstrap":  {"n": 2000, "block": 7}, # IC 95 % en test: bootstrap por BLOQUES de frames
                                               # consecutivos (los frames vecinos no son independientes)
    },
    "threshold_grid": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "dup_check": {"enabled": True, "max_hamming": 4},   # casi-duplicados entre pool y test (dHash 64 bits)

    # ── Misc ────────────────────────────────────────────────────────────────
    "amp":    True,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

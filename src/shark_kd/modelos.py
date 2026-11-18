# ════════════════════════════════════════════════════════════════════════════
#  Modelos
#  Profesores y estudiantes Mask R-CNN (incluye TiraNet-M y ParcialNet-T) y la interfaz común de profesores.
#
#  Este archivo se ejecuta en el espacio de nombres del notebook o script que lo
#  carga (ver shark_kd.preparar): por eso usa CFG, DEVICE, FOLDS… sin importarlos.
# ════════════════════════════════════════════════════════════════════════════

from torchvision.ops import FeaturePyramidNetwork
from torchvision.models import (
    mobilenet_v3_large, MobileNet_V3_Large_Weights,
    convnext_tiny, ConvNeXt_Tiny_Weights,
    swin_t, Swin_T_Weights,
    ResNet101_Weights, ResNeXt101_32X8D_Weights,
)


class StagesFPNBackbone(nn.Module):
    """Backbone genérico: recorre `features` y recoge las salidas de los índices
    indicados; las pasa por una FPN de 256 canales (+ 'pool').
    Sirve para MobileNetV3, ConvNeXt (NCHW) y Swin (NHWC → se permuta).
    Salida: OrderedDict {'0','1','2','3','pool'}, igual que los Mask R-CNN de torchvision."""
    def __init__(self, features, stage_idx, in_channels_list, out_channels=256, nhwc=False):
        super().__init__()
        self.features  = features
        self.stage_idx = list(stage_idx)
        self.nhwc      = nhwc
        self.fpn       = FeaturePyramidNetwork(in_channels_list, out_channels,
                                               extra_blocks=LastLevelMaxPool())
        self.out_channels = out_channels

    def forward(self, x):
        feats = OrderedDict()
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.stage_idx:
                f = x.permute(0, 3, 1, 2).contiguous() if self.nhwc else x
                feats[str(self.stage_idx.index(i))] = f
        return self.fpn(feats)


def _finalize(model: MaskRCNN, num_classes: int, image_size: int) -> MaskRCNN:
    """Cabezas para num_classes + MISMOS hiperparámetros de inferencia en todos los modelos."""
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes)
    in_feat_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_feat_mask, 256, num_classes)
    model.transform.min_size = (image_size,)
    model.transform.max_size = image_size
    nms = CFG["nms"]
    model.roi_heads.score_thresh       = nms["score_thresh"]
    model.roi_heads.nms_thresh         = nms["nms_thresh"]
    model.roi_heads.detections_per_img = nms["detections_per_img"]
    return model


# ═════════════════ Normalización para entrenamiento DESDE CERO ═════════════════
def _gn_layer(num_channels: int, max_groups: int = 32) -> nn.GroupNorm:
    """GroupNorm con el mayor número de grupos ≤ max_groups que divida a los canales."""
    g = min(max_groups, num_channels)
    while num_channels % g != 0:
        g -= 1
    return nn.GroupNorm(g, num_channels)


def convert_bn_to_gn(module: nn.Module) -> nn.Module:
    """Sustituye in-place cada BatchNorm2d por GroupNorm.
    Con lotes pequeños las estadísticas de BatchNorm son ruidosas y, sin pesos
    pre-entrenados, inutilizables; GroupNorm es el estándar para entrenar
    detectores desde cero (He et al., 'Rethinking ImageNet Pre-training', 2019)."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, _gn_layer(child.num_features))
        else:
            convert_bn_to_gn(child)
    return module


# ═══════════════════════════ ESTUDIANTES (desde cero) ═══════════════════════════
def build_student_mbv3(num_classes: int, image_size: int = 640) -> MaskRCNN:
    """Estudiante 1: Mask R-CNN + MobileNetV3-Large-FPN.
    scratch=True → weights=None (solo la arquitectura) y BatchNorm → GroupNorm."""
    scratch = CFG["student_scratch"]
    feats = mobilenet_v3_large(
        weights=None if scratch else MobileNet_V3_Large_Weights.DEFAULT).features
    if scratch:
        convert_bn_to_gn(feats)
    bb = StagesFPNBackbone(feats, stage_idx=[3, 6, 12, 16], in_channels_list=[24, 40, 112, 960])
    return _finalize(MaskRCNN(bb, num_classes=num_classes), num_classes, image_size)


def build_student_r18(num_classes: int, image_size: int = 640) -> MaskRCNN:
    """Estudiante 2: Mask R-CNN + ResNet-18-FPN.
    Misma familia residual que R50/R101/X101 → permite estudiar si la afinidad
    arquitectónica profesor-estudiante afecta a la destilación."""
    from torchvision.models import ResNet18_Weights
    scratch = CFG["student_scratch"]
    kw = dict(backbone_name="resnet18", trainable_layers=5,
              weights=None if scratch else ResNet18_Weights.IMAGENET1K_V1)
    if scratch:
        kw["norm_layer"] = _gn_layer      # sin esto usaría FrozenBatchNorm (inservible desde cero)
    bb = resnet_fpn_backbone(**kw)
    return _finalize(MaskRCNN(bb, num_classes=num_classes), num_classes, image_size)


STUDENT_ZOO = {"mbv3": build_student_mbv3, "r18": build_student_r18}
# (los estudiantes propios se añaden en la celda siguiente, que también define STUDENTS)


# ═══════════════════════════ PROFESORES (pre-entrenados) ═══════════════════════
def _tv_r50v1(nc, s):
    return _finalize(maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT), nc, s)

def _tv_r50v2(nc, s):
    return _finalize(maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT), nc, s)

def _tv_r101(nc, s):
    bb = resnet_fpn_backbone(backbone_name="resnet101",
                             weights=ResNet101_Weights.IMAGENET1K_V2, trainable_layers=5)
    return _finalize(MaskRCNN(bb, num_classes=nc), nc, s)

def _tv_x101(nc, s):
    bb = resnet_fpn_backbone(backbone_name="resnext101_32x8d",
                             weights=ResNeXt101_32X8D_Weights.IMAGENET1K_V2, trainable_layers=5)
    return _finalize(MaskRCNN(bb, num_classes=nc), nc, s)

def _tv_convnext_t(nc, s):
    feats = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT).features
    bb = StagesFPNBackbone(feats, stage_idx=[1, 3, 5, 7], in_channels_list=[96, 192, 384, 768])
    return _finalize(MaskRCNN(bb, num_classes=nc), nc, s)

def _tv_swin_t(nc, s):
    feats = swin_t(weights=Swin_T_Weights.DEFAULT).features
    bb = StagesFPNBackbone(feats, stage_idx=[1, 3, 5, 7], in_channels_list=[96, 192, 384, 768],
                           nhwc=True)
    return _finalize(MaskRCNN(bb, num_classes=nc), nc, s)


# nombre → (builder, backbone, pre-entrenamiento, qué aporta al diseño)
TEACHER_ZOO = {
    "r50v1":      (_tv_r50v1,      "ResNet-50-FPN",
                   "COCO (Mask R-CNN completo: backbone + FPN + cabezas)",
                   "Referencia clásica de dos etapas"),
    "r50v2":      (_tv_r50v2,      "ResNet-50-FPN v2",
                   "COCO (Mask R-CNN completo, receta de entrenamiento mejorada)",
                   "Misma capacidad que R50 v1, mejor receta"),
    "r101":       (_tv_r101,       "ResNet-101-FPN",
                   "ImageNet-1k V2 (solo backbone; FPN y cabezas al azar)",
                   "Mayor capacidad, misma familia"),
    "x101":       (_tv_x101,       "ResNeXt-101 32×8d-FPN",
                   "ImageNet-1k V2 (solo backbone; FPN y cabezas al azar)",
                   "Capacidad máxima del zoo"),
    "convnext_t": (_tv_convnext_t, "ConvNeXt-Tiny-FPN",
                   "ImageNet-1k (solo backbone; FPN y cabezas al azar)",
                   "CNN moderna"),
    "swin_t":     (_tv_swin_t,     "Swin-Tiny-FPN",
                   "ImageNet-1k (solo backbone; FPN y cabezas al azar)",
                   "Transformer jerárquico"),
}


def build_teacher(name: str, num_classes: int, image_size: int = 640) -> MaskRCNN:
    return TEACHER_ZOO[name][0](num_classes, image_size)


# ═══════════════════════════════ utilidades ════════════════════════════════════
def freeze_backbone(model: nn.Module):
    """Congela el cuerpo del backbone; deja entrenables FPN + RPN + roi_heads."""
    for name, p in model.named_parameters():
        p.requires_grad = not (name.startswith("backbone.") and ".fpn." not in name)

def unfreeze_all(model: nn.Module):
    for p in model.parameters():
        p.requires_grad = True

def count_params(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

@torch.no_grad()
def benchmark_latency(model, image_size=640, n=20, warmup=3):
    """Latencia media por imagen (ms), batch=1."""
    model.eval()
    x = [torch.rand(3, image_size, image_size, device=DEVICE)]
    for _ in range(warmup): model(x)
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n): model(x)
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    return 1000 * (time.time() - t0) / n

def count_flops(model, image_size=640):
    """GFLOPs por imagen (torch ≥ 2.1). None si no está disponible."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        model.eval()
        x = [torch.rand(3, image_size, image_size, device=DEVICE)]
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad(): model(x)
        return fc.get_total_flops() / 1e9
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
#  ESTUDIANTES PROPIOS — TiraNet-M (`strip_m`) y ParcialNet-T (`pi_t`)
#
#  Interfaz idéntica a mbv3 / r18: backbone de 4 etapas (strides 4/8/16/32)
#  → FPN de 256 canales (+ 'pool') → RPN y cabezas de Mask R-CNN de torchvision.
#  Ambos usan GroupNorm NATIVO (no se convierte desde BatchNorm) porque se
#  entrenan desde cero con lotes pequeños.
#
#  Las claves `strip_m` y `pi_t` son solo identificadores internos (carpetas y tablas);
#  el nombre que aparece en el documento es el de STUDENT_LABEL (celda de configuración).
# ═══════════════════════════════════════════════════════════════════════════════
def gn(C: int, ch_per_group: int = 16) -> nn.GroupNorm:
    """GroupNorm con ≈16 canales por grupo.

    Wu & He (2018) muestran que el error satura entre 8 y 32 canales por grupo.
    Fijar 'grupos = min(32, C)' (como hace `_gn_layer`) convierte las capas
    estrechas (16 o 24 canales) en InstanceNorm —1 canal por grupo—, que borra la
    magnitud relativa entre canales. Con C//16 grupos, una capa de 32 canales
    tiene 2 grupos, una de 512 tiene 32."""
    return nn.GroupNorm(max(1, C // ch_per_group), C)


# ───────────────────────────────────────────────────────────────────────────────
#  ESTUDIANTE 3 — TiraNet-M  (`strip_m`)
#  CNN "moderna" (estilo ConvNeXt) con núcleo grande separable para cuerpos
#  alargados. Anchos [64,128,256,512] = los de ResNet-18 → FPN y cabezas
#  idénticas a r18; solo cambia el cuerpo.
# ───────────────────────────────────────────────────────────────────────────────
class StripBlock(nn.Module):
    """Bloque residual de TiraNet.

    ANTECEDENTES (hay que citarlos): la idea de un depthwise cuadrado seguido de dos
    convoluciones "tira" ortogonales viene de SegNeXt (Guo et al., 2022; módulo MSCA, con
    ramas 7/11/21) y es el núcleo del backbone "StripNet" de Strip R-CNN (Yuan et al.,
    2025). Lo que cambia aquí: una sola rama, sumada como residuo (no usada como mapa de
    atención que multiplica la entrada), dentro de un bloque tipo ConvNeXt (una norma,
    una activación, cuello invertido ×4, LayerScale) con GroupNorm para entrenar desde cero.

        x ─► DW 7×7 ─► (+) DW 1×k ∘ DW k×1 ─► GN ─► 1×1 C→4C ─► GELU ─► 1×1 4C→C ─► ·γ ─► + x

    * Mezcla ESPACIAL (barata, O(C·k) pesos): un depthwise 7×7 más una rama
      "tira" 1×k seguida de k×1. La composición 1×k∘k×1 equivale a un núcleo
      k×k de rango 1 por canal: con k=11 el bloque ve una ventana efectiva de
      17×17 celdas pagando 49+22 = 71 pesos/canal en vez de 289.
      Es la pieza pensada para el tiburón: un objeto alargado cuya cabeza y
      cola el modelo tiende a detectar como instancias separadas.
    * Mezcla de CANALES (donde viven los parámetros): cuello de botella
      invertido ×4, como el MLP de un Transformer / ConvNeXt.
    * UNA normalización y UNA activación por bloque (ConvNeXt: "fewer norms,
      fewer activations"), y el flujo residual queda sin normalizar.
    * γ (LayerScale, Touvron et al. 2021) escala la rama: los 12 bloques
      empiezan "casi apagados" y la red se comporta al inicio como una red
      poco profunda, lo que estabiliza el entrenamiento desde cero."""

    def __init__(self, C: int, k: int = 11, expand: int = 4, ls_init: float = 1e-2):
        super().__init__()
        self.dw   = nn.Conv2d(C, C, 7, padding=3, groups=C)
        self.dw_h = nn.Conv2d(C, C, (1, k), padding=(0, k // 2), groups=C)
        self.dw_v = nn.Conv2d(C, C, (k, 1), padding=(k // 2, 0), groups=C)
        self.norm = gn(C)
        self.pw1  = nn.Conv2d(C, expand * C, 1)
        self.act  = nn.GELU()
        self.pw2  = nn.Conv2d(expand * C, C, 1)
        self.gamma = nn.Parameter(ls_init * torch.ones(C, 1, 1))

    def forward(self, x):
        y = self.dw(x)
        y = y + self.dw_v(self.dw_h(y))                 # núcleo grande separable
        y = self.pw2(self.act(self.pw1(self.norm(y))))  # mezcla de canales
        return x + self.gamma * y


class TiraNetM(nn.Module):
    """Cuerpo de TiraNet-M.  `features` + `stage_idx` siguen el contrato de
    StagesFPNBackbone: salidas en los índices 1,3,5,7 (strides 4,8,16,32).

    stem   : 3 convs 3×3 (s2, s1, s2) → stride 4, 64 canales.  Un stem
             convolucional (y no un "patchify" 4×4/4) es más fácil de optimizar
             sin pre-entrenamiento (Xiao et al. 2021, "Early convolutions help…").
    etapas : profundidades [2, 2, 6, 2], anchos [64, 128, 256, 512].
             Proporción 1:1:3:1 (ResNet-50, ConvNeXt, Swin): la etapa de stride 16
             es la más barata por bloque con resolución aún útil, y es el nivel
             '2' de la FPN donde caen los tiburones a 640 px.
    down   : GN → conv 3×3 stride 2 (solapado, mejor localización que 2×2/2;
             la norma antes de cambiar de resolución estabiliza — ConvNeXt §2.6)."""

    def __init__(self, widths=(64, 128, 256, 512), depths=(2, 2, 6, 2), k=11,
                 expand=4, ls_init=1e-2):
        super().__init__()
        w = list(widths)
        stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), gn(32), nn.GELU(),
            nn.Conv2d(32, 32, 3, stride=1, padding=1), gn(32), nn.GELU(),
            nn.Conv2d(32, w[0], 3, stride=2, padding=1), gn(w[0]),
        )
        layers = [stem]
        for i, (C, d) in enumerate(zip(w, depths)):
            layers.append(nn.Sequential(*[StripBlock(C, k, expand, ls_init) for _ in range(d)]))
            if i < 3:
                layers.append(nn.Sequential(gn(C), nn.Conv2d(C, w[i + 1], 3, stride=2, padding=1)))
        self.features  = nn.Sequential(*layers)   # [stem, S1, D1, S2, D2, S3, D3, S4]
        self.stage_idx = [1, 3, 5, 7]
        self.out_channels_list = w
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)   # ConvNeXt / ViT: estable sin pre-entrenamiento
                if m.bias is not None: nn.init.zeros_(m.bias)


# ───────────────────────────────────────────────────────────────────────────────
#  ESTUDIANTE 4 — ParcialNet-T  (`pi_t`)
#  Diseñado para CPU ARM (Raspberry Pi): pocas FLOPs *y* poco tráfico de
#  memoria, solo operadores estándar (conv, GN, ReLU, add, cat, pixel_unshuffle).
# ───────────────────────────────────────────────────────────────────────────────
class PartialBlock(nn.Module):
    """Bloque residual "parcial".

    ANTECEDENTE (hay que citarlo): es el bloque de FasterNet (Chen et al., 2023): PConv 3×3
    sobre 1/4 de los canales + dos 1×1. Lo que cambia aquí: GroupNorm ANTES del primer 1×1
    (FasterNet pone BatchNorm + activación entre los dos 1×1) e inicialización en cero del
    último 1×1. El bloque NO es una aportación propia; lo propio es la red que lo usa
    (reducción space-to-depth, reparto de profundidades y el módulo StripContext).

        x ─► [conv 3×3 densa sobre C/4 canales | identidad sobre 3C/4] ─► GN
          ─► 1×1 C→2C ─► ReLU ─► 1×1 2C→C ─► + x

    * Por qué NO depthwise: en CPU/ARM los depthwise tienen pocas FLOPs pero
      mucho acceso a memoria por FLOP (baja intensidad aritmética), así que
      rinden mal. Una conv 3×3 densa sobre 1/4 de los canales cuesta 1/16 de
      la conv completa en FLOPs y 1/4 en memoria, y el 1×1 posterior reparte
      la información espacial al resto de canales.
    * Expansión ×2 (no ×4): el 1×1 es el 85 % del costo del bloque; ×2 basta
      para un cuerpo de 1 M de parámetros y mantiene los tensores intermedios
      pequeños (caché de la Pi).
    * ReLU: la activación más barata y la que mejor cuantiza a int8."""

    def __init__(self, C: int, ratio: int = 4, expand: int = 2):
        super().__init__()
        self.cp   = C // ratio
        self.conv = nn.Conv2d(self.cp, self.cp, 3, padding=1)
        self.norm = gn(C)
        self.pw1  = nn.Conv2d(C, expand * C, 1)
        self.act  = nn.ReLU(inplace=True)
        self.pw2  = nn.Conv2d(expand * C, C, 1)

    def forward(self, x):
        a, b = torch.split(x, [self.cp, x.shape[1] - self.cp], dim=1)
        y = torch.cat([self.conv(a), b], dim=1)
        y = self.pw2(self.act(self.pw1(self.norm(y))))
        return x + y


class StripContext(nn.Module):
    """Contexto alargado con compuerta de canal (se usa SOLO en strides 16 y 32,
    donde los mapas son 40×40 y 20×20 y cuesta casi nada).

        y = ReLU(GN(DW 1×k ∘ DW k×1 (x)))        # núcleo k×k separable por canal
        g = hardsigmoid(1×1(GAP(y)))              # eSE: una sola FC (Lee & Park 2020)
        out = x + γ · g · y                       # γ = LayerScale (init 1e-2)

    La compuerta global decide, imagen a imagen, cuánto contexto de cuerpo entero
    inyectar en cada canal (útil cuando cambian turbidez, contraste o tinte)."""

    def __init__(self, C: int, k: int = 11, ls_init: float = 1e-2):
        super().__init__()
        self.dw_h = nn.Conv2d(C, C, (1, k), padding=(0, k // 2), groups=C)
        self.dw_v = nn.Conv2d(C, C, (k, 1), padding=(k // 2, 0), groups=C)
        self.norm = gn(C)
        self.fc   = nn.Conv2d(C, C, 1)
        self.gamma = nn.Parameter(ls_init * torch.ones(C, 1, 1))   # LayerScale: la rama arranca casi apagada

    def forward(self, x):
        y = F.relu(self.norm(self.dw_v(self.dw_h(x))))
        g = F.hardsigmoid(self.fc(y.mean(dim=(2, 3), keepdim=True)))
        return x + self.gamma * g * y


class SPDDown(nn.Module):
    """Reducción de resolución SIN pérdida: space-to-depth 2×2 (C → 4C) + 1×1 (4C → C_out) + GN.
    Un conv stride-2 descarta 3/4 de las posiciones; aquí se reordenan en canales
    (SPD-Conv, Sunkara & Luo 2022) y cuesta 4·C·C_out MACs por posición de salida
    frente a 9·C·C_out de un 3×3/2."""

    def __init__(self, C_in: int, C_out: int):
        super().__init__()
        self.pw   = nn.Conv2d(4 * C_in, C_out, 1)
        self.norm = gn(C_out)

    def forward(self, x):
        return self.norm(self.pw(F.pixel_unshuffle(x, 2)))


class ParcialNetT(nn.Module):
    """Cuerpo de ParcialNet-T. Salidas en índices 1,3,5,7 (strides 4,8,16,32).

    stem   : conv 3×3/2 (3→16) → GN → ReLU → SPD (16→32) → ReLU.   ≈0.1 GMAC a 640².
    etapas : anchos [32, 64, 128, 256] (la mitad de r18 en cada nivel),
             profundidades [1, 2, 4, 2]. Al duplicar canales cuando se halva la
             resolución, cada bloque cuesta lo mismo (~0.12 GMAC) en todas las
             etapas, así que la profundidad se reparte por utilidad: 1 bloque a
             stride 4 (caro en memoria, poco semántico), 4 a stride 16 (donde
             caben los tiburones), 2 a stride 32.
    ctx    : un StripContext al final de las etapas 3 y 4."""

    def __init__(self, widths=(32, 64, 128, 256), depths=(1, 2, 4, 2), k_ctx=11):
        super().__init__()
        w = list(widths)
        stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), gn(16), nn.ReLU(inplace=True),
            SPDDown(16, w[0]), nn.ReLU(inplace=True),
        )
        layers = [stem]
        for i, (C, d) in enumerate(zip(w, depths)):
            blocks = [PartialBlock(C) for _ in range(d)]
            if i >= 2:
                blocks.append(StripContext(C, k_ctx))
            layers.append(nn.Sequential(*blocks))
            if i < 3:
                layers.append(nn.Sequential(SPDDown(C, w[i + 1]), nn.ReLU(inplace=True)))
        self.features  = nn.Sequential(*layers)
        self.stage_idx = [1, 3, 5, 7]
        self.out_channels_list = w
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None: nn.init.zeros_(m.bias)
        # "Zero-init residual" (Goyal et al. 2017): el último 1×1 de cada bloque parte en 0,
        # así cada bloque empieza como identidad y la varianza del flujo residual no crece
        # con la profundidad (sin esto, la pérdida de máscara inicial era ~3× mayor).
        for m in self.modules():
            if isinstance(m, PartialBlock):
                nn.init.zeros_(m.pw2.weight)


# ───────────────────────────────────────────────────────────────────────────────
#  Builders (misma firma que build_student_mbv3 / build_student_r18)
# ───────────────────────────────────────────────────────────────────────────────
def build_student_strip_m(num_classes: int, image_size: int = 640) -> MaskRCNN:
    """Estudiante 3: Mask R-CNN + TiraNet-M-FPN (CNN moderna de núcleo grande,
    afín a los profesores convnext_t / swin_t)."""
    body = TiraNetM()
    bb = StagesFPNBackbone(body.features, stage_idx=body.stage_idx,
                           in_channels_list=body.out_channels_list)
    return _finalize(MaskRCNN(bb, num_classes=num_classes), num_classes, image_size)


def build_student_pi_t(num_classes: int, image_size: int = 640) -> MaskRCNN:
    """Estudiante 4: Mask R-CNN + ParcialNet-T-FPN (cuerpo para CPU ARM). Mismas
    FPN-256 y cabezas que los demás estudiantes → comparación controlada."""
    body = ParcialNetT()
    bb = StagesFPNBackbone(body.features, stage_idx=body.stage_idx,
                           in_channels_list=body.out_channels_list)
    return _finalize(MaskRCNN(bb, num_classes=num_classes), num_classes, image_size)


def build_student_pi_t_lite(num_classes: int, image_size: int = 640) -> MaskRCNN:
    """Perfil de DESPLIEGUE en Raspberry Pi (opcional, ver nota en el texto):
    FPN de 128 canales + cabezas estrechas + menos propuestas en test.
    El 80 % de las FLOPs de un Mask R-CNN a 640 px está en FPN + RPN + cabezas,
    no en el cuerpo; este perfil las recorta ~4×. Para destilar hace falta
    DistillationModule(..., student_channels=128): el módulo ya trae los
    adaptadores 1×1 (128→256) para PKD; solo hay que pasarle el ancho."""
    from torchvision.models.detection.faster_rcnn import TwoMLPHead
    from torchvision.models.detection.mask_rcnn import MaskRCNNHeads
    body = ParcialNetT()
    bb = StagesFPNBackbone(body.features, stage_idx=body.stage_idx,
                           in_channels_list=body.out_channels_list, out_channels=128)
    model = MaskRCNN(
        bb, num_classes=None,                      # obligatorio al pasar los predictores
        box_head=TwoMLPHead(128 * 7 * 7, 512),
        box_predictor=FastRCNNPredictor(512, num_classes),
        mask_head=MaskRCNNHeads(128, (128, 128, 128, 128), 1),
        mask_predictor=MaskRCNNPredictor(128, 128, num_classes),
        rpn_pre_nms_top_n_test=600, rpn_post_nms_top_n_test=300,
    )
    model = _finalize(model, num_classes, image_size)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(128, 128, num_classes)  # _finalize lo pone a 256
    return model


STUDENT_ZOO.update({"strip_m":   build_student_strip_m,
                    "pi_t":      build_student_pi_t,
                    "pi_t_lite": build_student_pi_t_lite})

# Estudiantes que entran en el experimento (CFG["student_names"])
_desconocidos = [k for k in STUDENT_NAMES if k not in STUDENT_ZOO]
assert not _desconocidos, f"Estudiantes sin constructor en STUDENT_ZOO: {_desconocidos}"
STUDENTS = {k: STUDENT_ZOO[k] for k in STUDENT_NAMES}
print("Estudiantes del experimento:", ", ".join(f"{k} ({STUDENT_LABEL.get(k, k)})" for k in STUDENT_NAMES))
print("Disponible además (no entra por defecto):",
      ", ".join(k for k in STUDENT_ZOO if k not in STUDENT_NAMES) or "—")


class FeatureHook:
    """Captura la salida del backbone+FPN (OrderedDict '0'..'3','pool') en cada forward."""
    def __init__(self): self.features = {}; self._h = None
    def clear(self):    self.features = {}
    def register(self, model: nn.Module):
        def _hook(module, inp, out):
            self.features = {k: v for k, v in out.items()}
        self._h = model.backbone.register_forward_hook(_hook)
    def remove(self):
        if self._h: self._h.remove()


class TeacherWrapper:
    """
    Interfaz común para cualquier profesor:
        predict(images, targets=None) -> list[dict(boxes, scores, labels, masks[N,H,W] prob)]
        features                      -> dict FPN del último predict (o {} si no aplica)
        supports_features             -> bool
    Las coordenadas están en el espacio image_size × image_size del estudiante.
    """
    name = "base"; family = "?"; pretrain = "?"; supports_features = False
    def predict(self, images, targets=None): raise NotImplementedError
    @property
    def features(self): return {}
    def info(self): return {"name": self.name, "family": self.family, "pretrain": self.pretrain}


class TorchvisionTeacher(TeacherWrapper):
    """Mask R-CNN de torchvision (cualquiera del TEACHER_ZOO), ya afinado en tiburones."""
    supports_features = True
    def __init__(self, name, model, family="", pretrain=""):
        self.name, self.model, self.family, self.pretrain = name, model.eval(), family, pretrain
        self.hook = FeatureHook(); self.hook.register(self.model)
        for p in self.model.parameters(): p.requires_grad = False

    @torch.no_grad()
    def predict(self, images, targets=None):
        self.hook.clear()
        outs = self.model(images)
        return [{"boxes": o["boxes"], "scores": o["scores"], "labels": o["labels"],
                 "masks": o["masks"][:, 0]} for o in outs]        # masks → [N,H,W] prob

    @property
    def features(self): return self.hook.features


class EnsembleTeacher(TeacherWrapper):
    """
    Ensamble de profesores: las detecciones del primer miembro son las 'anclas';
    cada ancla se fusiona (promedio de máscara suave y score) con las detecciones
    de los demás que la solapan (IoU ≥ iou_thr) y se conserva si al menos
    `min_votes` profesores la vieron. Las features FPN se promedian si todos
    los miembros las exponen.
    """
    def __init__(self, members, iou_thr=0.5, min_votes=None, name="ensemble"):
        self.members = members; self.iou_thr = iou_thr
        self.min_votes = min_votes or (len(members) // 2 + 1)
        self.name = name; self.family = "ensamble"; self.pretrain = "+".join(m.name for m in members)
        self.supports_features = all(m.supports_features for m in members)
        self._feats = {}

    @torch.no_grad()
    def predict(self, images, targets=None):
        preds = [m.predict(images, targets) for m in self.members]     # [M][B]
        if self.supports_features:
            keys = self.members[0].features.keys()
            self._feats = {k: torch.stack([m.features[k] for m in self.members]).mean(0) for k in keys}
        fused = []
        for b in range(len(images)):
            anchor = preds[0][b]
            boxes, scores, masks = [], [], []
            for i in range(len(anchor["boxes"])):
                votes, sc, mk = 1, [anchor["scores"][i]], [anchor["masks"][i]]
                for m in range(1, len(self.members)):
                    p = preds[m][b]
                    if len(p["boxes"]) == 0: continue
                    ious = box_iou(anchor["boxes"][i:i+1], p["boxes"])[0]
                    j = int(ious.argmax())
                    if ious[j] >= self.iou_thr:
                        votes += 1; sc.append(p["scores"][j]); mk.append(p["masks"][j])
                if votes >= self.min_votes:
                    boxes.append(anchor["boxes"][i]); scores.append(torch.stack(sc).mean())
                    masks.append(torch.stack(mk).mean(0))
            dev = images[0].device; H, W = images[b].shape[-2:]
            fused.append({
                "boxes":  torch.stack(boxes) if boxes else torch.zeros((0, 4), device=dev),
                "scores": torch.stack(scores) if scores else torch.zeros((0,), device=dev),
                "labels": torch.ones((len(boxes),), dtype=torch.int64, device=dev),
                "masks":  torch.stack(masks) if masks else torch.zeros((0, H, W), device=dev),
            })
        return fused

    @property
    def features(self): return self._feats

print("Interfaz de profesores lista: TorchvisionTeacher (6 arquitecturas) + EnsembleTeacher.")

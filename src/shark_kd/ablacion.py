# ════════════════════════════════════════════════════════════════════════════
#  Ablación de componentes
#  Versiones de ResNet-18 y ParcialNet-T con piezas desmontables y la lista de variantes.
#
#  Este archivo se ejecuta en el espacio de nombres del notebook o script que lo
#  carga (ver shark_kd.preparar): por eso usa CFG, DEVICE, FOLDS… sin importarlos.
# ════════════════════════════════════════════════════════════════════════════

# ═════════════ ParcialNet-T con componentes desmontables ═════════════
def _norm(C, on=True):
    return gn(C) if on else nn.Identity()

class PartialBlockAbl(nn.Module):
    """PartialBlock con normalización y conexión residual opcionales."""
    def __init__(self, C, ratio=4, expand=2, norm=True, residual=True):
        super().__init__()
        self.cp, self.residual = C // ratio, residual
        self.conv = nn.Conv2d(self.cp, self.cp, 3, padding=1)
        self.norm = _norm(C, norm)
        self.pw1  = nn.Conv2d(C, expand * C, 1)
        self.act  = nn.ReLU(inplace=True)
        self.pw2  = nn.Conv2d(expand * C, C, 1)
    def forward(self, x):
        a, b = torch.split(x, [self.cp, x.shape[1] - self.cp], dim=1)
        y = torch.cat([self.conv(a), b], dim=1)
        y = self.pw2(self.act(self.pw1(self.norm(y))))
        return x + y if self.residual else y

class StripContextAbl(nn.Module):
    """StripContext con normalización opcional (es una rama residual por definición)."""
    def __init__(self, C, k=11, ls_init=1e-2, norm=True):
        super().__init__()
        self.dw_h = nn.Conv2d(C, C, (1, k), padding=(0, k // 2), groups=C)
        self.dw_v = nn.Conv2d(C, C, (k, 1), padding=(k // 2, 0), groups=C)
        self.norm = _norm(C, norm)
        self.fc   = nn.Conv2d(C, C, 1)
        self.gamma = nn.Parameter(ls_init * torch.ones(C, 1, 1))
    def forward(self, x):
        y = F.relu(self.norm(self.dw_v(self.dw_h(x))))
        g = F.hardsigmoid(self.fc(y.mean(dim=(2, 3), keepdim=True)))
        return x + self.gamma * g * y

class DownAbl(nn.Module):
    """Reducción ×2: space-to-depth + 1×1 (SPD, la original) o conv 3×3 de paso 2; norma opcional."""
    def __init__(self, C_in, C_out, spd=True, norm=True):
        super().__init__()
        self.spd = spd
        self.pw  = nn.Conv2d(4 * C_in, C_out, 1) if spd else nn.Conv2d(C_in, C_out, 3, stride=2, padding=1)
        self.norm = _norm(C_out, norm)
    def forward(self, x):
        return self.norm(self.pw(F.pixel_unshuffle(x, 2) if self.spd else x))

class ParcialNetT_Abl(nn.Module):
    """ParcialNet-T con piezas desmontables. Con los valores por defecto es idéntica a
    ParcialNetT: mismas capas, mismo número de parámetros, misma inicialización."""
    def __init__(self, depths=(1, 2, 4, 2), widths=(32, 64, 128, 256), k_ctx=11,
                 norm=True, residual=True, ctx=True, spd=True):
        super().__init__()
        w = list(widths)
        stem = nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1), _norm(16, norm), nn.ReLU(inplace=True),
                             DownAbl(16, w[0], spd, norm), nn.ReLU(inplace=True))
        layers = [stem]
        for i, (C, d) in enumerate(zip(w, depths)):
            blocks = [PartialBlockAbl(C, norm=norm, residual=residual) for _ in range(d)]
            if ctx and i >= 2:
                blocks.append(StripContextAbl(C, k_ctx, norm=norm))
            layers.append(nn.Sequential(*blocks))
            if i < 3:
                layers.append(nn.Sequential(DownAbl(C, w[i + 1], spd, norm), nn.ReLU(inplace=True)))
        self.features, self.stage_idx, self.out_channels_list = nn.Sequential(*layers), [1, 3, 5, 7], w
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None: nn.init.zeros_(m.bias)
        if residual:                       # zero-init del último 1×1: solo tiene sentido con atajo
            for m in self.modules():
                if isinstance(m, PartialBlockAbl):
                    nn.init.zeros_(m.pw2.weight)

def build_pi_t_abl(**kw):
    def build(num_classes, image_size=640):
        body = ParcialNetT_Abl(**kw)
        bb = StagesFPNBackbone(body.features, stage_idx=body.stage_idx, in_channels_list=body.out_channels_list)
        return _finalize(MaskRCNN(bb, num_classes=num_classes), num_classes, image_size)
    return build


# ═════════════ ResNet-18 con componentes desmontables ═════════════
def build_resnet_abl(depths=(2, 2, 2, 2), norm=True, residual=True):
    """ResNet de bloques básicos + FPN. norm=False quita toda la normalización del cuerpo;
    residual=False hace que cada bloque devuelva solo su rama convolucional (sin sumar la entrada)."""
    def build(num_classes, image_size=640):
        from torchvision.models.resnet import ResNet, BasicBlock
        from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
        class BloqueSinResidual(BasicBlock):
            def forward(self, x):
                out = self.relu(self.bn1(self.conv1(x)))
                return self.relu(self.bn2(self.conv2(out)))
        norm_layer = _gn_layer if norm else (lambda c: nn.Identity())
        body = ResNet(BasicBlock if residual else BloqueSinResidual, list(depths), norm_layer=norm_layer)
        if not residual:                   # los atajos con proyección ya no se usan: se eliminan
            for m in body.modules():
                if isinstance(m, BasicBlock): m.downsample = None
        return _finalize(MaskRCNN(_resnet_fpn_extractor(body, 5), num_classes=num_classes), num_classes, image_size)
    return build


# arquitectura → {clave: (qué se quita, constructor)}
VARIANTES = {
    "r18": {
        "sin_norm":     ("sin normalización (GroupNorm) en el cuerpo",  build_resnet_abl(norm=False)),
        "sin_residual": ("sin conexiones residuales",                    build_resnet_abl(residual=False)),
        "menos_capas":  ("menos capas: bloques [2,2,2,2] → [1,1,1,1]",   build_resnet_abl(depths=(1, 1, 1, 1))),
    },
    "pi_t": {
        "sin_norm":     ("sin normalización (GroupNorm) en el cuerpo",  build_pi_t_abl(norm=False)),
        "sin_residual": ("sin conexiones residuales",                    build_pi_t_abl(residual=False)),
        "menos_capas":  ("menos capas: bloques [1,2,4,2] → [1,1,2,1]",   build_pi_t_abl(depths=(1, 1, 2, 1))),
        "sin_contexto": ("sin contexto alargado (StripContext)",         build_pi_t_abl(ctx=False)),
        "sin_spd":      ("reducción con conv 3×3/2 en vez de space-to-depth", build_pi_t_abl(spd=False)),
    },
}
COMPLETA = {"r18": build_resnet_abl(), "pi_t": build_pi_t_abl()}


def n_params(build):
    m = build(CFG["num_classes"], CFG["image_size"]); n = count_params(m)[0]; del m; gc.collect(); return n
def n_body(build):
    """Parámetros del CUERPO (sin FPN ni cabezas): lo único que cambia entre variantes."""
    m = build(CFG["num_classes"], CFG["image_size"])
    body = m.backbone.features if hasattr(m.backbone, "features") else m.backbone.body
    n = sum(p.numel() for p in body.parameters()); del m; gc.collect(); return n
def n_norms(build):
    m = build(CFG["num_classes"], CFG["image_size"])
    body = m.backbone.features if hasattr(m.backbone, "features") else m.backbone.body
    n = sum(isinstance(x, (nn.GroupNorm, nn.BatchNorm2d)) for x in body.modules()); del m; gc.collect(); return n

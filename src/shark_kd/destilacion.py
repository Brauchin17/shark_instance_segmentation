# ════════════════════════════════════════════════════════════════════════════
#  Destilación
#  PKD sobre características + destilación de salidas (máscaras y clases), con balance por EMA.
#
#  Este archivo se ejecuta en el espacio de nombres del notebook o script que lo
#  carga (ver shark_kd.preparar): por eso usa CFG, DEVICE, FOLDS… sin importarlos.
# ════════════════════════════════════════════════════════════════════════════

def pkd_loss(s: torch.Tensor, t: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Pearson-correlation KD (Cao et al., 2022): normaliza cada mapa de canal
    (media 0, var 1 sobre el espacio) antes del MSE. Invariante a escala y
    offset → apto para profesores heterogéneos.
    """
    def _norm(x):
        x = x.float()
        m = x.mean(dim=(2, 3), keepdim=True); v = x.var(dim=(2, 3), keepdim=True, unbiased=False)
        return (x - m) / torch.sqrt(v + eps)
    return F.mse_loss(_norm(s), _norm(t))


class DistillationModule(nn.Module):
    """
    Pérdida total = task_loss + Σ w_i · balance_i · L_i   con
      L_feat : PKD / MSE entre niveles FPN del estudiante (vía adapter 1×1 si difieren canales)
               y del profesor  — solo si teacher.supports_features
      L_mask : BCE entre los logits de máscara del estudiante (28×28 sobre las ROIs del
               profesor) y la máscara suave del profesor recortada con roi_align
      L_cls  : KL entre la distribución de clase del estudiante (T) y la del profesor
    balance_i = EMA(task_loss) / EMA(L_i)  (si kd['balance']) → cada término entra con
    la magnitud de la task loss; los pesos w_i fijan la proporción relativa.
    """
    def __init__(self, kd_cfg: dict, num_classes: int, student_channels=256, teacher_channels=256,
                 ema_momentum=0.9):
        super().__init__()
        self.cfg = kd_cfg; self.num_classes = num_classes; self.m = ema_momentum
        self.adapters = nn.ModuleDict({
            lvl: (nn.Identity() if student_channels == teacher_channels
                  else nn.Conv2d(student_channels, teacher_channels, 1))
            for lvl in kd_cfg.get("feat_levels", ("0", "1", "2", "3"))
        })
        self.register_buffer("ema_task", torch.tensor(-1.0))
        self.register_buffer("ema_feat", torch.tensor(-1.0))
        self.register_buffer("ema_out",  torch.tensor(-1.0))

    # ── helpers ──────────────────────────────────────────────────────────────
    def _ema(self, name, value):
        buf = getattr(self, name)
        v = float(value.detach())
        buf.fill_(v if buf < 0 else self.m * float(buf) + (1 - self.m) * v)
        return float(buf)

    def _balance(self, name, task_loss, kd_loss):
        if not self.cfg.get("balance", True) or not self.training:
            return 1.0
        t = self._ema("ema_task", task_loss); k = self._ema(name, kd_loss)
        return t / (k + 1e-8)

    def _select_rois(self, t_pred, target):
        """ROIs del profesor: score ≥ thr y (opcional) IoU ≥ match_gt_iou con algún GT."""
        keep = t_pred["scores"] >= self.cfg.get("teacher_score_thresh", 0.5)
        gt_iou = self.cfg.get("match_gt_iou", None)
        if gt_iou is not None:
            if len(target["boxes"]) == 0:
                return torch.zeros_like(keep)
            ious = box_iou(t_pred["boxes"], target["boxes"])
            keep = keep & (ious.max(dim=1).values >= gt_iou)
        return keep

    # ── pérdidas ─────────────────────────────────────────────────────────────
    def feature_loss(self, s_feats, t_feats):
        kind = self.cfg.get("feat")
        if not kind or not t_feats:
            return None
        losses = []
        for lvl, adapter in self.adapters.items():
            if lvl not in s_feats or lvl not in t_feats: continue
            s = adapter(s_feats[lvl]); t = t_feats[lvl].detach()
            if s.shape[-2:] != t.shape[-2:]:
                s = F.interpolate(s, size=t.shape[-2:], mode="bilinear", align_corners=False)
            losses.append(pkd_loss(s, t) if kind == "pkd" else F.mse_loss(s.float(), t.float()))
        return torch.stack(losses).mean() if losses else None

    def output_loss(self, student, s_feats, t_preds, targets, image_shapes):
        want_mask, want_cls = self.cfg.get("out_mask", True), self.cfg.get("out_cls", True)
        if not (want_mask or want_cls):
            return None, {}
        boxes_list, soft_masks, soft_cls = [], [], []
        for tp, tg in zip(t_preds, targets):
            keep = self._select_rois(tp, tg)
            if keep.sum() == 0: continue
            b = tp["boxes"][keep].detach().float(); boxes_list.append(b)
            if want_mask:
                m = tp["masks"][keep].detach().float()[:, None]                       # [K,1,H,W]
                rois = torch.cat([torch.arange(len(b), device=b.device, dtype=torch.float32)[:, None], b], 1)
                M = student.roi_heads.mask_roi_pool.output_size[0] * 2                 # 14 → 28
                soft_masks.append(roi_align(m, rois, (M, M), 1.0, sampling_ratio=2, aligned=True)[:, 0])
            if want_cls:
                p = torch.zeros((len(b), self.num_classes), device=b.device)
                s = tp["scores"][keep].detach().float().clamp(0, 1)
                p[:, 0] = 1 - s; p[torch.arange(len(b)), tp["labels"][keep]] = s
                soft_cls.append(p)
        if not boxes_list:
            return None, {}
        # sólo los niveles que usa MultiScaleRoIAlign ('0'..'3')
        feats = OrderedDict((k, v) for k, v in s_feats.items() if k in student.roi_heads.box_roi_pool.featmap_names)
        losses, details = [], {}
        if want_mask:
            mf = student.roi_heads.mask_roi_pool(feats, boxes_list, image_shapes)
            logits = student.roi_heads.mask_predictor(student.roi_heads.mask_head(mf))     # [K,C,28,28]
            labels = torch.cat([torch.ones(len(b), dtype=torch.int64, device=logits.device) for b in boxes_list])
            logits = logits[torch.arange(len(labels)), labels]
            l_mask = F.binary_cross_entropy_with_logits(logits.float(), torch.cat(soft_masks))
            losses.append(l_mask); details["kd_mask"] = float(l_mask)
        if want_cls:
            T = self.cfg.get("temperature", 2.0)
            bf = student.roi_heads.box_roi_pool(feats, boxes_list, image_shapes)
            cls_logits, _ = student.roi_heads.box_predictor(student.roi_heads.box_head(bf))
            l_cls = F.kl_div(F.log_softmax(cls_logits.float() / T, dim=1), torch.cat(soft_cls),
                             reduction="batchmean") * (T ** 2)
            losses.append(l_cls); details["kd_cls"] = float(l_cls)
        return torch.stack(losses).sum(), details

    def forward(self, student, task_losses: dict, s_feats: dict, teacher_feats: dict,
                t_preds: list, targets: list, image_shapes: list):
        task = sum(task_losses.values())
        total = task
        details = {k: float(v) for k, v in task_losses.items()}
        details["task_loss"] = float(task)

        lf = self.feature_loss(s_feats, teacher_feats)
        if lf is not None:
            w = self.cfg.get("feat_weight", 1.0) * self._balance("ema_feat", task, lf)
            total = total + w * lf; details["kd_feat"] = float(lf)

        lo, d = self.output_loss(student, s_feats, t_preds, targets, image_shapes)
        if lo is not None:
            w = self.cfg.get("out_weight", 1.0) * self._balance("ema_out", task, lo)
            total = total + w * lo; details.update(d); details["kd_out"] = float(lo)

        details["distill_loss"] = float(total - task)
        details["total_loss"]   = float(total)
        return total, details

"""Independent, fail-closed tomato input gate; no disease softmax is used here."""
import math
import threading
from pathlib import Path

from project_paths import WEIGHTS_DIR

import torch
from PIL import ImageStat
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from data_processing.preprocessing import inference_transform

DEFAULT_GUARD = WEIGHTS_DIR / "input_guard.pt"
GUARD_CLASSES = ["tomato_leaf", "other_leaf", "non_leaf"]
ACCEPTANCE_RULE = "tomato_classifier"


def make_backbone():
    model = resnet18(weights=None)
    model.fc = nn.Identity()
    return model


def validate_guard(packet):
    if not isinstance(packet, dict) or packet.get("kind") != "tomato_input_guard" or packet.get("format_version") != 1:
        raise ValueError("Unsupported input-guard checkpoint.")
    meta = packet.get("metadata", {})
    if (meta.get("classes") != GUARD_CLASSES or meta.get("architecture") != "imagenet_resnet18_linear"
            or meta.get("image_size") != 224 or meta.get("preprocessing") != "resize"):
        raise ValueError("Invalid input-guard metadata.")
    for name in ("threshold", "similarity_threshold"):
        value = meta.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid input-guard threshold.")
    shapes = {"weight": (3, 512), "bias": (3,)}
    for name, shape in shapes.items():
        value = packet.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or not torch.isfinite(value).all():
            raise ValueError("Invalid input-guard classifier.")
    refs = packet.get("references")
    if (not isinstance(refs, torch.Tensor) or refs.ndim != 2 or refs.shape[1] != 512
            or not 1 <= refs.shape[0] <= 4096 or not torch.isfinite(refs).all()
            or (refs.norm(dim=1) < 1e-6).any()):
        raise ValueError("Invalid input-guard reference features.")
    return meta


def quality_reason(image):
    # A detail check, not a green-pixel rule: yellow/brown diseased leaves remain eligible.
    if max(ImageStat.Stat(image.resize((64, 64))).stddev) < 2.0:
        return "no_detail"
    return None


def accepted_tomato(probabilities, detail_ok, threshold):
    """Use the deployment decision for either one image or a batch."""
    return (probabilities[..., 0] >= threshold) & (probabilities.argmax(-1) == 0) & detail_ok


class InputGuard:
    def __init__(self, checkpoint=DEFAULT_GUARD, device="cpu"):
        self.path = Path(checkpoint)
        self.device = torch.device(device)
        self.model = None
        self.metadata = {}
        self.loaded_stamp = None
        self.error = ""
        self.lock = threading.RLock()
        self.transform = inference_transform(224, "color")

    def status(self):
        with self.lock:
            try:
                stat = self.path.stat()
            except FileNotFoundError:
                self.model, self.metadata, self.loaded_stamp = None, {}, None
                self.error = "缺少輸入檢查模型，請安裝示範套件或訓練輸入檢查模型。"
            else:
                stamp = (stat.st_mtime_ns, stat.st_size)
                if stamp != self.loaded_stamp:
                    self.model, self.metadata = None, {}
                    self.loaded_stamp = stamp
                    try:
                        packet = torch.load(self.path, map_location="cpu", weights_only=True)
                        metadata = validate_guard(packet)
                        model = make_backbone()
                        model.load_state_dict(packet["backbone_state_dict"], strict=True)
                        if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
                            raise ValueError("Non-finite input-guard backbone weights.")
                        self.model = model.to(self.device).eval()
                        self.weight = packet["weight"].float().to(self.device)
                        self.bias = packet["bias"].float().to(self.device)
                        self.references = F.normalize(packet["references"].float().to(self.device), dim=1)
                        self.metadata = metadata
                        self.error = ""
                    except Exception as error:
                        self.model = None
                        self.error = "輸入檢查模型無法載入，已停止辨識。請檢查模型或重新訓練。"
                        print(f"Input guard loading failed: {error}", flush=True)
            return dict(ready=self.model is not None, message=self.error or "輸入檢查模型已就緒",
                        acceptance_rule=ACCEPTANCE_RULE)

    def check(self, image):
        with self.lock:
            if not self.status()["ready"]:
                raise RuntimeError(self.error)
            reason = quality_reason(image)
            if reason:
                return dict(accepted=False, reason=reason, tomato_score=None, similarity=None)
            with torch.inference_mode():
                features = self.model(self.transform(image).unsqueeze(0).to(self.device)).float()
                if not torch.isfinite(features).all() or (features.norm(dim=1) < 1e-6).any():
                    raise RuntimeError("輸入檢查模型輸出無效，已停止辨識。")
                features = F.normalize(features, dim=1)
                probabilities = F.linear(features, self.weight, self.bias).softmax(1)[0]
                similarity = (features @ self.references.T).max()
                if not torch.isfinite(probabilities).all() or not torch.isfinite(similarity):
                    raise RuntimeError("輸入檢查模型輸出無效，已停止辨識。")
                score, distance = float(probabilities[0]), float(similarity)
            # Similarity is diagnostic only; field photos need not match training backgrounds.
            accepted = bool(accepted_tomato(probabilities, True, self.metadata["threshold"]))
            return dict(accepted=accepted, reason="passed" if accepted else "out_of_scope",
                        tomato_score=score, similarity=distance)


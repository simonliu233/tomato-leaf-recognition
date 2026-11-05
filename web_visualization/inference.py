"""Read existing checkpoints and reuse their exact preprocessing and class order."""

import csv
from datetime import datetime, timezone
import io
import math
from pathlib import Path
import threading
from time import perf_counter
import warnings

import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from data_processing.preprocessing import inference_transform
from model_training.input_guard import InputGuard
from model_training.models import build_model
from project_paths import GUARD_RESULTS_DIR, WEIGHTS_DIR, resolve_image_path

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 24_000_000
LABELS = {
    "Tomato___Bacterial_spot": ("細菌性斑點病", "Bacterial spot"),
    "Tomato___Early_blight": ("早疫病", "Early blight"),
    "Tomato___Late_blight": ("晚疫病", "Late blight"),
    "Tomato___Leaf_Mold": ("葉黴病", "Leaf mold"),
    "Tomato___Septoria_leaf_spot": ("斑枯病", "Septoria leaf spot"),
    "Tomato___Spider_mites Two-spotted_spider_mite": ("二斑葉蟎危害", "Two-spotted spider mite"),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("番茄黃化捲葉病毒病", "Yellow leaf curl virus"),
    "Tomato___healthy": ("健康葉片", "Healthy leaf"),
    "Tomato___Target_Spot": ("靶斑病", "Target spot"),
    "Tomato___Tomato_mosaic_virus": ("番茄花葉病毒病", "Tomato mosaic virus"),
}


def label_info(name):
    title, english = LABELS.get(name, (name.split("___")[-1].replace("_", " "),) * 2)
    return dict(class_name=name, title=title, english=english, healthy=name == "Tomato___healthy")


def decode_image(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("請上傳大小不超過 10 MB 的圖片。")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
                if min(image.size) < 32:
                    raise ValueError("圖片太小，請使用寬高至少 32 像素的葉片照片。")
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError("圖片超過 2,400 萬像素，請縮小後再上傳。")
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("請使用靜態 JPG、PNG 或 WebP 圖片。")
                image.load()
                corrected = ImageOps.exif_transpose(image).convert("RGBA")
                background = Image.new("RGBA", corrected.size, "white")
                return Image.alpha_composite(background, corrected).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("無法讀取圖片，請使用完整有效的 JPG、PNG 或 WebP 檔案。") from error


def default_checkpoint():
    candidates = []
    for name in ("trained_model.pt", "model_optimized.pt", "model_full.pt"):
        path = WEIGHTS_DIR / name
        try:
            if path.is_file():
                candidates.append((path.stat().st_mtime_ns, name, path))
        except FileNotFoundError:
            continue  # A concurrent atomic replacement will be noticed next time.
    # Do not include newer smoke-test or archived checkpoints in model discovery.
    return max(candidates)[2] if candidates else WEIGHTS_DIR / "model_full.pt"


class Predictor:
    def __init__(self, checkpoint=None, device="cpu", guard_path=None):
        self.automatic = checkpoint is None
        self.path = Path(checkpoint).resolve() if checkpoint else default_checkpoint()
        self.device = torch.device(device)
        self.guard = InputGuard(guard_path or WEIGHTS_DIR / "input_guard.pt", device=device)
        self.lock = threading.RLock()
        self.loaded_stamp = None
        self.model = None
        self.metadata = {}
        self.error = ""
        self.examples = []
        self.refresh()

    def refresh(self):
        if self.automatic:
            self.path = default_checkpoint()
        try:
            stat = self.path.stat()
            stamp = (str(self.path), stat.st_mtime_ns, stat.st_size)
        except FileNotFoundError:
            stamp = (str(self.path), None, None)
        if stamp == self.loaded_stamp:
            return
        self.loaded_stamp = stamp
        self.model, self.metadata, self.examples = None, {}, []
        try:
            self.load()
            self.error = ""
            print(f"Loaded disease checkpoint: {self.path}", flush=True)
        except Exception as error:
            self.model, self.metadata, self.examples = None, {}, []
            self.error = "最新模型無法載入，已停止辨識；請檢查權重或重新匯出後再試。"
            print(f"Disease checkpoint loading failed: {error}", flush=True)

    def load(self):
        packet = torch.load(self.path, map_location="cpu", weights_only=True)
        if not isinstance(packet, dict) or packet.get("format_version") != 1:
            raise ValueError("Unsupported disease checkpoint format")
        meta = packet["metadata"]
        names = meta["classes"]
        if (not isinstance(names, list) or not 2 <= len(names) <= 64
                or not all(isinstance(n, str) and n.startswith("Tomato___") for n in names)
                or len(set(names)) != len(names)):
            raise ValueError("Invalid class order")
        size = meta["image_size"]
        if type(size) is not int or not 56 <= size <= 1024 or size % 28:
            raise ValueError("Invalid image size")
        if meta["representation"] not in {"color", "grayscale"}:
            raise ValueError("Unsupported image representation")
        mean, std = meta["mean"], meta["std"]
        if (len(mean) != 3 or len(std) != 3 or not all(math.isfinite(v) for v in [*mean, *std])
                or min(std) <= 0):
            raise ValueError("Invalid normalization")
        model = build_model(meta["architecture"], len(names), meta["hyperparameters"]["dropout"],
                            pretrained=False, image_size=size)
        model.load_state_dict(packet["state_dict"], strict=True)
        if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
            raise ValueError("Non-finite model weights")
        self.transform = inference_transform(size, meta["representation"], mean, std,
                                             meta.get("preprocessing", "resize"))
        self.model = model.to(self.device).eval()
        self.metadata = meta
        self.examples = self.find_examples()

    def find_examples(self):
        # Fixed first held-out sample per requested class; never selected by prediction.
        manifest = GUARD_RESULTS_DIR / "manifest.csv"
        wanted = ["Tomato___healthy", "Tomato___Early_blight", "Tomato___Bacterial_spot"]
        found = {}
        if manifest.is_file():
            with manifest.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    name = row["category"]
                    if (row["split"] == "test" and row["variant"] == "clean"
                            and name in wanted and name in self.metadata["classes"] and name not in found):
                        try:
                            found[name] = resolve_image_path(row["path"])
                        except FileNotFoundError:
                            continue
        return [dict(path=found[name], **label_info(name)) for name in wanted if name in found]

    def status(self):
        with self.lock:
            self.refresh()
            return self._status()

    def _status(self):
        guard_status = self.guard.status()
        meta = self.metadata
        def metric(name):
            value = meta.get(name)
            return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None
        return dict(ready=self.model is not None and guard_status["ready"],
                    message=self.error or ("模型與輸入檢查已就緒" if guard_status["ready"] else guard_status["message"]),
                    model=dict(name=self.path.name, architecture=meta.get("architecture", "—"),
                               selection_mode="latest" if self.automatic else "fixed",
                               checkpoint_updated_at=(datetime.fromtimestamp(self.loaded_stamp[1] / 1e9, timezone.utc).isoformat()
                                                      if self.loaded_stamp and self.loaded_stamp[1] is not None else None),
                               device=str(self.device), image_size=meta.get("image_size"),
                               representation=meta.get("representation"),
                               classes=[label_info(n) for n in meta.get("classes", [])],
                               validation_macro_f1=metric("validation_macro_f1"),
                               validation_macro_recall=metric("validation_macro_recall"),
                               validation_selection_score=metric("validation_selection_score"),
                               selected_by=meta.get("optimization_selected_by", meta.get("selected_by")),
                               best_epoch=meta.get("best_epoch")),
                    examples=[dict(id=i, title=e["title"], english=e["english"], url=f"/samples/{i}.jpg")
                              for i, e in enumerate(self.examples)],
                    max_bytes=MAX_BYTES)

    def predict(self, image):
        with self.lock:
            self.refresh()
            return self._predict(image)

    def _predict(self, image):
        started = perf_counter()
        status = self._status()
        if not status["ready"]:
            raise RuntimeError(self.error or "輸入檢查模型尚未就緒。")
        gate = self.guard.check(image)
        base = dict(guard=gate, model=status["model"],
                    image=dict(width=image.width, height=image.height))
        if not gate["accepted"]:
            message = ("圖片缺少可辨識的細節，請換一張清晰的葉片照片。" if gate["reason"] == "no_detail"
                       else "這張圖片未通過番茄葉片檢查。請讓單片番茄葉片佔據畫面主要部分，再試一次。")
            return dict(status="rejected", message=message, predictions=[],
                        elapsed_ms=round((perf_counter() - started) * 1000), **base)
        with torch.inference_mode():
            logits = self.model(self.transform(image).unsqueeze(0).to(self.device))
            if logits.shape != (1, len(self.metadata["classes"])) or not torch.isfinite(logits).all():
                raise RuntimeError("模型輸出無效，請檢查權重。")
            probabilities = logits.float().softmax(1)[0].cpu().tolist()
        predictions = sorted([dict(**label_info(name), score=score)
                              for name, score in zip(self.metadata["classes"], probabilities)],
                             key=lambda row: row["score"], reverse=True)
        return dict(status="ok", predictions=predictions,
                    elapsed_ms=round((perf_counter() - started) * 1000), **base)

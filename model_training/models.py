"""Three-block custom CNN and torchvision transfer baseline."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from pathlib import Path

from project_paths import WEIGHTS_DIR, installed_demo


class SimpleCNN(nn.Module):
    """Three Conv-BN-ReLU-MaxPool blocks, global average pooling and a linear head."""

    def __init__(self, classes, dropout=0.3, image_size=224):
        super().__init__()
        # Keep the existing factory interface and project image-size contract.
        if image_size < 56 or image_size % 28:
            raise ValueError("image_size must be a multiple of 28 and at least 56.")

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 224 -> 112

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 112 -> 56

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 56 -> 28
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(128, classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x


class SpatialMean(nn.Module):
    def forward(self, images):
        return images.mean(dim=(-2, -1), keepdim=True)


def build_model(name, classes, dropout=0.3, pretrained=True, image_size=224):
    if name == "cnn":
        return SimpleCNN(classes, dropout, image_size)
    if name != "resnet18":
        raise ValueError(f"Unknown model: {name}")
    # The shipped guard contains the same fixed ImageNet feature extractor.
    # Reuse it offline when the original torchvision cache is unavailable.
    guard_path = WEIGHTS_DIR / "input_guard.pt"
    demo = installed_demo() if pretrained and not guard_path.is_file() else None
    if demo is not None:
        guard_path = demo / guard_path.name
    cached = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    if pretrained and not cached.is_file() and guard_path.is_file():
        from model_training.input_guard import validate_guard
        packet = torch.load(guard_path, map_location="cpu", weights_only=True)
        validate_guard(packet)
        model = resnet18(weights=None)
        incompatible = model.load_state_dict(packet["backbone_state_dict"], strict=False)
        if set(incompatible.missing_keys) != {"fc.weight", "fc.bias"} or incompatible.unexpected_keys:
            raise ValueError("Invalid fixed ImageNet feature weights in input_guard.pt")
        if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
            raise ValueError("Non-finite fixed ImageNet feature weights.")
    else:
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
    # Equivalent global average, without CUDA adaptive-pooling's nondeterministic backward.
    model.avgpool = SpatialMean()
    model.requires_grad_(False)
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, classes))
    return model


def set_training_stage(model, name, fine_tune, fine_tune_layers=1):
    model.train()
    if name == "resnet18":
        model.requires_grad_(False)
        model.fc.requires_grad_(True)
        model.layer4.requires_grad_(fine_tune)
        model.layer3.requires_grad_(fine_tune and fine_tune_layers == 2)
        # Frozen features include BatchNorm running statistics, not only weights.
        model.eval()
        model.fc.train()
        model.layer4.train(fine_tune)
        model.layer3.train(fine_tune and fine_tune_layers == 2)


def make_optimizer(model, name, hp, settings=None):
    if name == "cnn":
        return torch.optim.AdamW(model.parameters(), lr=hp.lr, weight_decay=hp.weight_decay)
    factor = getattr(settings, "backbone_lr_factor", 0.1)
    groups = [{"params": model.fc.parameters(), "lr": hp.lr},
              {"params": model.layer4.parameters(), "lr": hp.lr * factor}]
    if getattr(settings, "fine_tune_layers", 1) == 2:
        groups.append({"params": model.layer3.parameters(), "lr": hp.lr * factor})
    return torch.optim.AdamW(groups, weight_decay=hp.weight_decay)

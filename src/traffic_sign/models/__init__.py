"""模型工厂：按配置构建 VGG11（轻量分类头）与 ResNet18。"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_model(config: dict) -> nn.Module:
    """输入 [N,3,H,W]，输出 [N,43] logits，不含 softmax。"""
    dataset = config["dataset"]
    settings = config["model"]
    num_classes = dataset["num_classes"]
    name = settings["name"]

    if name == "vgg11":
        model = models.vgg11(weights=None)
        head = settings["vgg_head"]
        # vgg.forward 的固定顺序是 features → avgpool → flatten → classifier
        model.avgpool = nn.AdaptiveAvgPool2d(tuple(head["pool_size"]))
        layers: list[nn.Module] = []
        in_features = 512
        for dim in head["hidden_dims"]:
            layers += [nn.Linear(in_features, dim), nn.ReLU()]
            in_features = dim
        layers += [nn.Dropout(head["dropout"]), nn.Linear(in_features, num_classes)]
        model.classifier = nn.Sequential(*layers)
        return model

    if name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    raise ValueError(f"不支持的模型: {name}")

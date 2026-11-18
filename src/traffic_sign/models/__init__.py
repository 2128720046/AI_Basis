"""统一 Paddle 模型工厂；各模型的结构实现独立维护。"""
from .resnet import build_resnet18
from .vgg import build_vgg11


def build_model(config):
    if config["model"]["pretrained"]:
        raise ValueError("当前仅支持从头训练，不自动下载预训练权重")
    builders = {"resnet18": build_resnet18, "vgg11": build_vgg11}
    try:
        builder = builders[config["model"]["name"]]
    except KeyError as exc:
        raise ValueError("不支持的模型") from exc
    return builder(config)

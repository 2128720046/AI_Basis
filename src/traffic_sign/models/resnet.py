"""ResNet18：标准卷积主体、43 类输出、从头训练。"""
from paddle.vision.models import resnet18


def build_resnet18(config):
    return resnet18(pretrained=False, num_classes=config["dataset"]["num_classes"])

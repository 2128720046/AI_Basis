"""ResNet18：支持显式设置首个 MaxPool 步幅，43 类输出，从头训练。"""
from paddle.nn import MaxPool2D
from paddle.vision.models import resnet18


def build_resnet18(config):
    model = resnet18(pretrained=False, num_classes=config["dataset"]["num_classes"])
    stride = config["model"].get("resnet_stem_pool_stride", 2)
    if stride != 2:
        model.maxpool = MaxPool2D(kernel_size=3, stride=stride, padding=1)
    return model

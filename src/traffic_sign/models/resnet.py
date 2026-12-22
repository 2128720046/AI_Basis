"""ResNet18：支持显式设置首个 MaxPool 步幅，43 类输出，从头训练。"""
from paddle.nn import MaxPool2D
from paddle.vision.models import resnet18


def build_resnet18(config):
    """创建 43 类 ResNet18；可按配置调整首个 MaxPool 的步幅。"""
    # 不加载预训练权重，输出类别数来自配置。
    model = resnet18(pretrained=False, num_classes=config["dataset"]["num_classes"])
    # 默认步幅为 2；旧快照没有该字段时也用 2，保持向后兼容。
    stride = config["model"].get("resnet_stem_pool_stride", 2)
    # 步幅改为 1 可保留更高空间分辨率；参数形状不变，只改变特征图尺寸。
    if stride != 2:
        model.maxpool = MaxPool2D(kernel_size=3, stride=stride, padding=1)
    return model

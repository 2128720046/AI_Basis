"""统一 Paddle 模型工厂；各模型的结构实现独立维护。"""
from .resnet import build_resnet18
from .vgg import build_vgg11


def build_model(config):
    """根据配置中的模型名创建 ResNet18 或 VGG11，并返回未做 softmax 的模型。"""
    # 当前项目只做从头训练；预训练开关一旦为 True 就直接拒绝，避免静默下载权重。
    if config["model"]["pretrained"]:
        raise ValueError("当前仅支持从头训练，不自动下载预训练权重")
    # 用映射表把配置名绑定到各自独立的构造函数。
    builders = {"resnet18": build_resnet18, "vgg11": build_vgg11}
    try:
        builder = builders[config["model"]["name"]]
    except KeyError as exc:
        raise ValueError("不支持的模型") from exc
    return builder(config)

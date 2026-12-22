"""VGG11：卷积主体加共享配置指定的轻量分类头。"""
from paddle import nn
from paddle.vision.models import vgg11


def build_vgg11(config):
    """创建 43 类 VGG11，并用轻量分类头替换原版的大型全连接层。"""
    # 避免先分配标准 VGG 的大型全连接层。
    # num_classes=0 避免先分配标准 VGG 的大型全连接层，之后再挂自定义分类头。
    model = vgg11(pretrained=False, num_classes=0)
    # 读取分类头配置，当前固定为 1×1 池化、256 维隐层和 dropout 0.5。
    head = config["model"]["vgg_head"]
    # 把卷积特征图压缩为 1×1，得到 512 维特征向量。
    model.avgpool = nn.AdaptiveAvgPool2D(tuple(head["pool_size"]))
    # 按 hidden_dims 逐层堆叠 Linear + ReLU，in_features 从 512 开始更新。
    layers, in_features = [], 512
    for dim in head["hidden_dims"]:
        layers += [nn.Linear(in_features, dim), nn.ReLU()]
        in_features = dim
    # 最后加 Dropout 和 43 类输出层；模型输出 logits，softmax 留给评估/推理。
    layers += [nn.Dropout(head["dropout"]), nn.Linear(in_features, config["dataset"]["num_classes"])]
    model.classifier = nn.Sequential(*layers)
    model.num_classes = config["dataset"]["num_classes"]
    return model

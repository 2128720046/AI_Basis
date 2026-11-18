"""VGG11：卷积主体加共享配置指定的轻量分类头。"""
from paddle import nn
from paddle.vision.models import vgg11


def build_vgg11(config):
    # 避免先分配标准 VGG 的大型全连接层。
    model = vgg11(pretrained=False, num_classes=0)
    head = config["model"]["vgg_head"]
    model.avgpool = nn.AdaptiveAvgPool2D(tuple(head["pool_size"]))
    layers, in_features = [], 512
    for dim in head["hidden_dims"]:
        layers += [nn.Linear(in_features, dim), nn.ReLU()]
        in_features = dim
    layers += [nn.Dropout(head["dropout"]), nn.Linear(in_features, config["dataset"]["num_classes"])]
    model.classifier = nn.Sequential(*layers)
    model.num_classes = config["dataset"]["num_classes"]
    return model

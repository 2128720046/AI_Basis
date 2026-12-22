"""指标计算：Accuracy、Macro-P/R/F1、逐类召回与混淆矩阵。"""

from __future__ import annotations

import numpy as np


def compute_metrics(y_true, y_pred, num_classes: int = 43) -> dict:
    """计算 Accuracy、Macro-P/R/F1、逐类指标和混淆矩阵。"""
    # 转成一维 int64 数组，并拒绝长度不一致、空输入或越界标签。
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.ndim != 1 or y_true.shape != y_pred.shape or not len(y_true):
        raise ValueError("指标输入必须为非空、等长的一维标签数组")
    if np.any(y_true < 0) or np.any(y_true >= num_classes) or np.any(y_pred < 0) or np.any(y_pred >= num_classes):
        raise ValueError("标签超出类别范围")
    # 混淆矩阵第 i 行是真实类别，第 j 列是预测类别；np.add.at 支持重复索引累加。
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)

    # 真阳性是每类对角线；support 是每类真实样本数，predicted 是每类被预测次数。
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    # 分母为 0 的类别按约定记 0，避免 NaN 污染后续均值和日志。
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator,
                   out=np.zeros_like(tp), where=denominator > 0)

    return {
        # Accuracy 按样本总数加权；Macro 指标对固定的 43 类等权平均。
        "accuracy": float(tp.sum() / cm.sum()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "support": support.astype(int).tolist(),
        "confusion": cm,
    }

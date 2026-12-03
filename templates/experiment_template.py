"""
标准可复现 ML / PyTorch 实验启动模板（对标竞赛 template.cpp）。

工程铁律：
1. 任何实验必须先固定随机种子（seed_everything）。
2. 数据切分必须在一切归一化、编码、特征统计之前完成（严防 Data Leakage）。
3. 每次改动只变一个变量，并打印关键张量 Shape 与验证集核心指标对比。
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class ExperimentConfig:
    """实验超参数与路径配置（集中管理，避免散落魔法数字）。"""

    seed: int = 42
    test_size: float = 0.2
    experiment_name: str = "baseline_template"


def seed_everything(seed: int = 42) -> None:
    """固定 Python、NumPy 与 PyTorch（若已安装）的随机种子，确保实验可复现。"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_device() -> str:
    """自动检测并返回可用计算设备（cuda / mps / cpu）。"""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def run_experiment(cfg: ExperimentConfig) -> dict[str, Any]:
    """
    实验主流程骨架：示范“先切分 → Pipeline 内部 fit 预处理 → 验证集评估”的防泄露范式。
    在未安装第三方 ML 库的基础 Python 环境下也可安全运行并给出明确提示。
    """
    seed_everything(cfg.seed)
    device = get_device()
    print(f"[启动] 实验名称: {cfg.experiment_name} | 随机种子: {cfg.seed} | 设备: {device}")

    try:
        import numpy as np  # type: ignore
        from sklearn.datasets import make_classification  # type: ignore
        from sklearn.linear_model import LogisticRegression  # type: ignore
        from sklearn.metrics import roc_auc_score  # type: ignore
        from sklearn.model_selection import train_test_split  # type: ignore
        from sklearn.pipeline import Pipeline  # type: ignore
        from sklearn.preprocessing import StandardScaler  # type: ignore
    except ImportError as exc:
        print(
            f"[提示] 当前环境尚未安装基础 ML 依赖（缺少 {exc.name}），"
            "模板骨架验证通过；请按 day0 计划在 WSL ~/.venvs/ai 中安装依赖后再跑全量实验。"
        )
        return {"status": "env_not_ready", "device": device}

    # 1. 生成或加载数据（此处用合成二分类数据示范）
    X, y = make_classification(
        n_samples=600,
        n_features=12,
        n_informative=6,
        weights=[0.7, 0.3],
        random_state=cfg.seed,
    )

    # 2. 铁律：先分层切分，严禁在切分前对全量数据做 StandardScaler / 缺失值填充
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=cfg.test_size,
        stratify=y,
        random_state=cfg.seed,
    )
    print(f"[数据] 训练集 Shape: {np.shape(X_train)} | 验证集 Shape: {np.shape(X_val)}")

    # 3. 将预处理封装进 Pipeline，确保只在 X_train 上 fit
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=cfg.seed)),
        ]
    )
    pipe.fit(X_train, y_train)

    # 4. 在独立验证集评估指标（关注概率排序指标 ROC-AUC，而非单一阈值 Accuracy）
    val_probs = pipe.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, val_probs)
    print(f"[结果] Validation ROC-AUC: {val_auc:.4f}")

    return {"status": "ok", "device": device, "val_auc": float(val_auc)}


def main() -> None:
    t0 = time.perf_counter()
    cfg = ExperimentConfig()
    run_experiment(cfg)
    elapsed = time.perf_counter() - t0
    print(f"[完成] 总耗时: {elapsed:.3f}s")


if __name__ == "__main__":
    main()

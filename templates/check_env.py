"""
本地 WSL / 云端（Kaggle / 魔搭）通用环境与算力一键自检脚本（对标 stress.sh）。

特点：
1. 纯标准库起步，未安装任何第三方包时也能正常执行（退出码 0）并给出安装指引。
2. 逐项检查 Python 解释器、WSL 状态、常用数据科学/DL 库版本与 GPU CUDA 可用性。
"""

from __future__ import annotations

import importlib
import os
import platform
import sys
from pathlib import Path


CORE_PACKAGES = [
    ("numpy", "数值计算基础"),
    ("pandas", "表格数据处理"),
    ("sklearn", "经典机器学习与 Pipeline（包名 scikit-learn）"),
    ("matplotlib", "实验曲线与可视化"),
    ("torch", "PyTorch 深度学习核心"),
    ("transformers", "Hugging Face 模型与分词器生态"),
]


def is_wsl() -> bool:
    """判断当前是否运行在 WSL（Windows Subsystem for Linux）环境。"""
    release = platform.release().lower()
    if "microsoft" in release or "wsl" in release:
        return True
    return "WSL_DISTRO_NAME" in os.environ


def check_packages() -> dict[str, bool]:
    """逐项检测核心库是否可导入及其版本号。"""
    results: dict[str, bool] = {}
    print("\n=== 2. 核心依赖库检测 ===")
    for mod_name, desc in CORE_PACKAGES:
        try:
            mod = importlib.import_module(mod_name)
            version = getattr(mod, "__version__", "未知版本")
            print(f"  [OK] {mod_name:<14} {version:<12} ({desc})")
            results[mod_name] = True
        except ImportError:
            print(f"  [--] {mod_name:<14} 未安装       ({desc})")
            results[mod_name] = False
        except Exception as exc:
            print(f"  [!!] {mod_name:<14} 导入异常     ({type(exc).__name__}: {exc})")
            results[mod_name] = False
    return results


def check_gpu(has_torch: bool) -> None:
    """检测 PyTorch CUDA / GPU 可用性并执行小型矩阵乘法烟雾测试。"""
    print("\n=== 3. GPU / 算力状态检测 ===")
    if not has_torch:
        print("  [提示] 未安装 torch，跳过 CUDA 检测。")
        print("  [建议] 本地无独显属于正常情况：Phase 0 仅需 CPU；GPU 训练请切至 Kaggle（2×T4）或魔搭（A10）。")
        return

    import torch  # type: ignore

    print(f"  PyTorch 版本: {torch.__version__} | 编译 CUDA 版本: {torch.version.cuda}")
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"  [OK] 检测到 {gpu_count} 张可用 GPU：")
        for idx in range(gpu_count):
            props = torch.cuda.get_device_properties(idx)
            vram_gb = props.total_memory / (1024 ** 3)
            print(f"       - GPU {idx}: {props.name} ({vram_gb:.1f} GB VRAM)")
        # 执行最小矩阵乘法烟雾测试
        a = torch.randn((256, 256), device="cuda")
        b = torch.randn((256, 256), device="cuda")
        c = a @ b
        torch.cuda.synchronize()
        print(f"  [OK] CUDA 矩阵乘法烟雾测试通过（输出 Shape: {tuple(c.shape)}）")
    else:
        print("  [信息] 当前为 CPU 模式（无可用 CUDA GPU）。")
        print("  [策略] 本地 WSL 负责阅读代码、预处理与小规模原型验证；GPU 训练任务统一提交至 Kaggle / 魔搭。")


def main() -> None:
    print("=== 1. 基础运行环境 ===")
    print(f"  操作系统: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"  是否 WSL: {'是' if is_wsl() else '否'}")
    print(f"  Python 版本: {sys.version.split()[0]}")
    print(f"  Python 路径: {sys.executable}")
    print(f"  当前工作目录: {Path.cwd()}")

    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    print(f"  虚拟环境状态: {'已激活 (' + sys.prefix + ')' if in_venv else '未激活（系统全局 Python）'}")

    if platform.system() == "Linux" and str(Path.cwd()).startswith("/mnt/") and in_venv:
        if sys.prefix.startswith("/mnt/"):
            print("  [警告] 当前虚拟环境建在 Windows 挂载盘 /mnt/ 下，pip/uv IO 极慢，建议迁移至 ~/.venvs/ai ！")

    pkg_status = check_packages()
    check_gpu(pkg_status.get("torch", False))
    print("\n[自检完成]")


if __name__ == "__main__":
    main()

# 计算机本科 AI 实战 52 周学习计划（2026.12 – 2027.11）

本仓库为面向计算机专业本科生的 **52 周（12 个月）AI 工程与系统实战学习计划**，结合「随身轻薄本（WSL2）+ RTX 5060 主力机（WSL2 GPU 直通）+ 云端算力与 API 池（Colab Pro 额度 / Google AI Studio / Kaggle 2×T4 / 魔搭 24GB A10）」三层协同架构编排。

---

## 目录结构

```text
.
├── 总计划/
│   └── 总计划.md                     # 52 周五阶段作战表、A/B/C 三轨分工与验收红黄绿灯
├── week1/
│   ├── week1计划.md                  # 第 1 周逐日执行计划（Day 1–Day 7）
│   └── day0/
│       └── day0计划.md               # Day 0 启动配置、账号与三层算力初始化
├── templates/
│   ├── experiment_template.py        # 可复现 ML / PyTorch 标准实验启动模板
│   └── check_env.py                  # 本地 WSL / RTX 5060 / 云端 GPU 一键自检脚本
├── 实验与避坑本.md                    # 固定 6 列费曼实验与避坑记录本
├── 指令.md                           # WSL + uv + RTX 5060 (cu128) + Kaggle 常用命令速查
└── .vscode/
    └── settings.json                 # VS Code 编辑器统一配置
```

---

## 快速入口

- **长期总纲**：[总计划.md](./总计划/总计划.md)
- **本周计划**：[week1计划.md](./week1/week1计划.md)
- **Day 0 启动**：[day0计划.md](./week1/day0/day0计划.md)
- **费曼避坑本**：[实验与避坑本.md](./实验与避坑本.md)

---

## 在另一台电脑（如 RTX 5060 主力机）同步与验卡

```bash
git clone https://github.com/Dreamt-Deer-Waking-Fish/ai-learning-plan.git
cd ai-learning-plan

# 在 WSL2 创建原生虚拟环境并安装适配 Blackwell (sm_120) 的 PyTorch cu128
uv venv ~/.venvs/ai --python 3.12
source ~/.venvs/ai/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install numpy pandas scikit-learn matplotlib

# 运行环境与 GPU 矩阵乘法烟雾测试
python templates/check_env.py
```

# Week 1 — Day 1 执行计划

> 所属周期：[总计划.md](../../总计划/总计划.md) → [week1计划.md](../week1计划.md) → [day0计划.md](../day0/day0计划.md) → **Day 1**
>
> **今日总时长**：2 小时（如尚未完成 Day 0 平台账号注册与 `~/.venvs/ai` 环境安装，可先花 20–30 分钟收尾再进入 Block 2）
> **今日核心主题**：NumPy/Pandas 工具直觉、线性回归、MSE 损失函数与手动梯度下降实现

---

## 一、今日工程避坑红线（动手前必读）

1. **数学补强红线**：遇到向量/矩阵写法卡壳时先跑代码看 Shape，**绝不回头从头啃《高数》《线代》或《西瓜书》**；仅按需查阅 `3Blue1Brown`。
2. **框架切换红线**：MLCC 的编程练习主要基于 `TensorFlow / Keras`，今天**只借 Colab 跑通看懂概念与流程**，自己动手一律用纯 `NumPy`（不用 Keras 写自己的模型）。
3. **无 AI 代写红线（Phase 0–1）**：今天本地手写梯度下降不过 30 行，**关闭 AI 代码补全**，自己排查矩阵乘法维度（`(N, d) @ (d, 1)` vs `(N,)` 广播坑）。
4. **单实验止损红线**：代码/报错卡壳满 **40 分钟**立刻止损——把样本截断成 10 条手算一遍前向与梯度，一分钟定位 Bug。

---

## 二、分时段执行流程（4 个计时 Block，共 120 分钟）

### Block 1｜环境热身与前置速览（20 分钟）

- [ ] **激活本地 WSL 环境并自检**（若 Day 0 已配置完毕，2 分钟跑通）：
  ```bash
  source ~/.venvs/ai/bin/activate
  cd "/mnt/e/刘李宏本科/long long/ai"
  python templates/check_env.py
  ```
- [ ] **速览 MLCC 前置知识**：打开 [前置条件与预备知识（中文版）](https://developers.google.com/machine-learning/crash-course/prereqs-and-prework?hl=zh-cn)，快速过一遍 **NumPy UltraQuick Tutorial** 与 **Pandas UltraQuick Tutorial**（重点记住数组切片、`shape`、`@` 矩阵乘法与广播规则，不必逐字死背）。

---

### Block 2｜Google MLCC 单元 1：线性回归与梯度下降（45 分钟）

> 打开 [Google MLCC 中文版](https://developers.google.com/machine-learning/crash-course?hl=zh-cn) 进入单元 1（Linear Regression），按以下 3 步推进：

1. **概念与直觉（20 分钟）**：
   - 吃透线性模型 $y' = b + w_1 x_1$、均方误差（MSE / $L_2$ Loss）与梯度下降（Gradient Descent）的更新方向。
   - **必玩官方交互模拟器**：重点拖动 **Learning Rate（学习率）** 滑块：
     - 观察学习率过小时 Loss 下降极慢；
     - 观察学习率合适时平滑收敛；
     - 观察学习率过大时 Loss **剧烈震荡甚至发散爆炸（NaN）**。
2. **跑通第 1 个 Colab 练习（15 分钟）**：
   - 点击单元 1 末尾的 Colab 编程练习，点击 `Connect` 跑通全部 Cell，重点看它是如何划分特征/标签、观察训练 Loss 曲线与验证误差的。
   - **看懂流程后立即关闭 Colab**，不背它的 Keras API。
3. **思考留痕（10 分钟）**：
   - 问自己 2 个问题：① 为什么线性回归常用 MSE 而不是 MAE（与导数光滑性、对大误差惩罚有何关系）？② Batch Size = 1（SGD）、Mini-Batch 与 Full-Batch 各自在收敛稳定性和速度上的区别？

---

### Block 3｜本地纯 NumPy 手写梯度下降实战（40 分钟）

在 `week1/day1/` 目录下新建文件 `gd_linear_regression.py`，**不依赖 `sklearn` 和 `torch`，只用 `numpy` 和 `matplotlib` 从零实现线性回归训练**：

1. **核心数学公式（动手前先在草稿纸核对 Shape）**：
   - 样本矩阵 $X \in \mathbb{R}^{N \times 1}$，真实标签 $y \in \mathbb{R}^{N \times 1}$（**注意保持列向量 `(N, 1)`，防止与 `(N,)` 发生静默广播 Bug**）。
   - 预测值：$\hat{y} = X w + b$
   - 均方误差：$\text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$
   - 梯度推导：
     $$\frac{\partial L}{\partial w} = \frac{2}{N} X^T (\hat{y} - y), \quad \frac{\partial L}{\partial b} = \frac{2}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)$$
   - 参数更新：$w \leftarrow w - \eta \frac{\partial L}{\partial w}, \quad b \leftarrow b - \eta \frac{\partial L}{\partial b}$

2. **必做对比实验（每次只改 `lr` 一个变量）**：
   - 构造合成数据：$y = 3.5x + 2.0 + \text{噪声}$（$N = 200$，可先跑 `x` 未归一化 vs `x` 放大到 `1000` 倍，体验特征尺度对梯度的影响！）。
   - 分别测试 3 组学习率：`lr = 0.001`、`lr = 0.05`、`lr = 0.8`（迭代 100 步）：
     - 打印最终学到的 $w, b$ 是否逼近真实值 `3.5, 2.0`；
     - 用 `matplotlib` 保存一张 3 条 Loss 曲线对比图 `loss_lr_compare.png`。
   - *(进阶小挑战，如时间充裕)*：把 `x` 的取值范围从 `[0, 1]` 放大到 `[0, 1000]`，观察原本能收敛的 `lr = 0.05` 是否直接爆炸，体会明天/后天要学的 **特征归一化（Normalization）** 为什么能救命。

---

### Block 4｜按需复盘、Git 提交与明日预热（15 分钟）

1. **按需记录 [实验与避坑本.md](../../实验与避坑本.md)（10 分钟）**：
   - **不硬凑条数**：如果今天踩到了广播 Shape 坑（`(N, 1)` vs `(N,)`）、学习率爆炸，或做出“未归一化导致梯度爆炸”的直观对比结论，花 3 分钟按 6 列记录下来；顺风顺水则可留空。
2. **Git 归档与明日预热（5 分钟）**：
   - 把今日代码提交并推到 GitHub：
     ```bash
     git add -A
     git commit -m "feat(w1d1): 完成 MLCC 单元 1 与纯 NumPy 梯度下降学习率对比"
     git -c http.proxy= push
     ```
   - **明日 Day 2 预览**：MLCC 单元 2–3（逻辑回归、混淆矩阵、Precision/Recall、ROC-AUC）+ 大米二分类 Colab 练习 + Google `Problem Framing`（45 分钟）。

---

## 三、Day 1 硬检查点（全部打勾才算收工）

- [ ] **1. 环境与前置**：WSL `~/.venvs/ai` 可正常激活，已浏览 MLCC 前置 `NumPy`/`Pandas` 极速教程。
- [ ] **2. MLCC 单元 1 通关**：完整体验交互模拟器并跑通第 1 个 Colab 练习（看懂即止，不深陷 Keras）。
- [ ] **3. 纯 NumPy 手写跑通**：在 `week1/day1/gd_linear_regression.py` 独立写出梯度下降，正确还原 $w \approx 3.5, b \approx 2.0$，并观察到 `lr` 过大发散、过小慢收敛的 Loss 曲线差异。
- [ ] **4. 归档同步**：代码已提交至 GitHub `ai-learning-plan` 仓库，真实踩坑或实验结论已按需写入避坑本。

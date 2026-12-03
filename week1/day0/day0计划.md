# Week 1 — Day 0 启动计划（2 小时内必须做完）

> 所属周期：[总计划.md](../../总计划/总计划.md) → [week1计划.md](../week1计划.md) → **Day 0**
>
> **目标**：今晚花 **90–120 分钟**将首批必用 AI 学习账号、免费 GPU 算力池、常用书签、本地 WSL2（`uv` + `~/.venvs/ai`）与云端 Kaggle T4 GPU 双工作流、以及工程模板全部落地并亲手跑通，明天直接无缝进入 **Day 1** 学习与实验打卡。

---

## 一、时间安排建议（共约 90–120 分钟）

| 阶段 | 建议耗时 | 核心事项 | 当前进度 |
| :--- | :---: | :--- | :---: |
| **Step 1：账号、免费算力与书签** | 45 分钟 | 注册/认证 5 个立即可用平台账号（重点完成 Kaggle 手机验证），收藏 6 个核心书签 | 待你手动完成 |
| **Step 2：本机现状与已落地工程件** | 15 分钟 | 确认本地 WSL2 + 云端 GPU 双栈分工，逐项检查已生成的工程模板与避坑本 | **工程文件已落地至工作区** |
| **Step 3：亲手跑通本地与云端双流** | 45 分钟 | 在 WSL 安装 `uv` 建 `~/.venvs/ai` 跑通 `check_env.py`；在 Kaggle 开启 `GPU T4 x2` 探活 | 待你上手实操 |
| **Step 4：内化铁律与明日就绪** | 15 分钟 | 记牢 4 条开局铁律与排雷清单，明确 Day 1 学习与动手任务 | 待你确认收尾 |

---

## 二、Step 1：首批账号、免费算力与核心书签（需手动完成）

> **策略：按阶段按需激活，不一次性瞎注册浪费额度！**
> `Modal Starter`（每月 \$30）和 `阿里云高校 300 元无门槛券` 留待 **Phase 2 / Phase 3** 再激活；今天只办理立即要用到的 5 个账号，并彻底避开已失效/过时福利。

### 1. 注册并认证 5 个立即可用平台
- [ ] **GitHub Student Developer Pack（学生包）**：[https://education.github.com/pack](https://education.github.com/pack)
  - 用高校 `.edu` 邮箱或学信网在籍证明申请（审核可能需数天，今晚先提交！），可解锁 GitHub Copilot、JetBrains 全家桶、Azure \$100/年与 Codespaces。
- [ ] **Kaggle（主力免费 GPU 练兵场）**：[https://www.kaggle.com](https://www.kaggle.com)
  - 注册后**务必在 Settings 完成手机号验证**，立即解锁每周 **30 小时双卡 Tesla T4 + 20 小时 TPU v5e-8**（注：旧款 P100 已于 2026 年 9 月退役，选加速卡统一选 `GPU T4 x2`）。
- [ ] **魔搭 ModelScope（国内无阻免费 A10 备用）**：[https://www.modelscope.cn](https://www.modelscope.cn)
  - 注册并绑定阿里云账号，保留新用户 36–100 小时免费 24GB A10 GPU 额度（国内下载模型与数据集极快）。
- [ ] **Hugging Face（开源模型与课程主站）**：[https://huggingface.co](https://huggingface.co)
  - 注册账号并留意后续 Token 安全（绝不硬编码进代码）。
- [ ] **Google Colab & Google AI Studio（已持 Gemini Pro 会员额度）**：[https://colab.research.google.com](https://colab.research.google.com) / [https://aistudio.google.com](https://aistudio.google.com)
  - 直接用已有 Pro 会员账号登录，核对控制台显示的 Colab Compute Units 余额与 AI Studio API Key / RPM 配额（注：Colab 额度用于外出补充 GPU，AI Studio 额度在 Phase 2 用于 Agent 与批量 Eval 开发；若控制台某 Key 仍归属免费层，切勿上传隐私代码或密钥）。

### 2. 收藏 6 个核心高频书签（加入浏览器书签栏）
- [ ] **Google MLCC 中文版**：[https://developers.google.com/machine-learning/crash-course?hl=zh-cn](https://developers.google.com/machine-learning/crash-course?hl=zh-cn)
- [ ] **Google 工业工程指南库（Rules of ML / Tuning Playbook）**：[https://developers.google.com/machine-learning/guides](https://developers.google.com/machine-learning/guides)
- [ ] **Karpathy《Zero to Hero》主页**：[https://karpathy.ai/zero-to-hero.html](https://karpathy.ai/zero-to-hero.html)
- [ ] **PyTorch 官方教程中心**：[https://docs.pytorch.org/tutorials/](https://docs.pytorch.org/tutorials/)
- [ ] **AlphaXiv（替代已关停的 Papers with Code）**：[https://www.alphaxiv.org/](https://www.alphaxiv.org/)
- [ ] **Hugging Face Daily Papers**：[https://huggingface.co/papers](https://huggingface.co/papers)

---

## 三、Step 2：双机 + 云端三层算力分工与已落地工程件确认

### 1. 双机与云端三层算力协同分工
- **层 1 — 当前随身轻薄本（WSL2 Ubuntu `Python 3.12.3`，无独显）**：日常带去教室/图书馆，负责刷课、读代码、跑 `NumPy`/`scikit-learn` 轻实验与写 Agent/Eval 代码（虚拟环境建在 Linux 原生目录 `~/.venvs/ai`）。
- **层 2 — 固定工位 RTX 5060 主力机（8GB VRAM，WSL2 GPU 直通）**：Phase 1–3 核心主力，负责 Karpathy 手写与 100M–200M `mini-llm-from-scratch` 训练、本地 `Ollama`/`vLLM` 跑 4-bit 4B–8B 模型、`Unsloth` 跑 1.5B–4B QLoRA，以及后续 OpenAI Triton / CUDA 与 `ncu` 硬件带宽剖析。
  - **重要架构红线**：RTX 5060 属于 Blackwell 架构（`sm_120`），装 PyTorch 必须选 **CUDA 12.8+（`cu128`）**，切忌误装 `cu118`/`cu121`/`cu124`。
- **层 3 — 云端大显存算力与 API 池（Colab Pro 额度 / AI Studio / Kaggle 2×T4 / 魔搭 24GB A10）**：承接超过 8GB 显存的长上下文 7B–14B 微调、外出无卡时的 GPU 实验，以及 Phase 2 的批量 Agent / LLM-as-a-Judge 评测调用。

### 2. 已落地至当前工作区的工程文件（逐项打开确认）
- [x] **VS Code 工作区配置**：[.vscode/settings.json](../../.vscode/settings.json)（已配置 UTF-8、LF 换行与 `~/.venvs/ai` 默认解释器路径）
- [x] **文件 A — 标准实验启动模板**：[experiment_template.py](../../templates/experiment_template.py)（含 `seed_everything`、设备自动检测、先分层切分再进 `Pipeline` 的防泄露范式）
- [x] **文件 B — 环境与算力一键自检**：[check_env.py](../../templates/check_env.py)（本地 WSL 与 Kaggle/魔搭通用的版本及 CUDA 矩阵乘法烟雾测试）
- [x] **个人费曼《实验与避坑本》**：[实验与避坑本.md](../../实验与避坑本.md)（固定 6 列：`日期 | 模块与实验 | 核心原理/指标 | 踩坑/异常断层 | 排查信号与工程铁律 | D+3 / D+7 复盘`）
- [x] **常用命令速查**：[指令.txt](../../指令.txt)（集中收录 `uv`、Jupyter 与可选 `.bashrc` 快捷函数）

---

## 四、Step 3：亲手跑通本地 WSL + 云端 GPU 双工作流（务必亲自敲一遍）

### 1. 用 WSL 模式在 VS Code 打开本项目
在 Windows 终端（PowerShell）输入（**注意路径含空格，必须加双引号**）：
```powershell
wsl code "/mnt/e/刘李宏本科/long long/ai"
```
- [ ] 确认 VS Code 左下角显示 `WSL: Ubuntu`，内置终端默认为 `bash`。

### 2. 在 WSL 创建原生虚拟环境并安装 Phase 0 基础包
在 VS Code 的 WSL 终端依次执行（如之前未装过 `uv`，先执行第一条安装）：
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

mkdir -p ~/.venvs
uv venv ~/.venvs/ai --python 3.12
source ~/.venvs/ai/bin/activate

uv pip install numpy pandas scikit-learn matplotlib jupyterlab ipykernel
```
> **为什么建在 `~/.venvs/ai` 而不是当前文件夹？** 因为 `/mnt/e/` 是 Windows NTFS 挂载盘，WSL 在 `/mnt/` 下读写成千上万个 Python 包小文件会比 Linux 原生文件系统慢 10 倍以上！

### 3. 本地运行环境自检与实验模板
```bash
cd "/mnt/e/刘李宏本科/long long/ai"
python templates/check_env.py
python templates/experiment_template.py
```
- [ ] 确认 `check_env.py` 打印 `虚拟环境状态: 已激活 (.../.venvs/ai)` 且 `numpy`/`pandas`/`sklearn`/`matplotlib` 全绿 `[OK]`；
- [ ] 确认 `experiment_template.py` 正常输出 `Validation ROC-AUC` 分数并零报错退出。

### 4. 云端 Kaggle 2×T4 GPU 首次探活
1. 登录 [Kaggle](https://www.kaggle.com) → 点击左侧 `Create` → `New Notebook`。
2. 右侧栏 `Notebook options` → `Accelerator` 选择 **`GPU T4 x2`**。
3. 在 Cell 中粘贴并运行以下 4 行探活代码：
```python
import torch
print("CUDA:", torch.cuda.is_available(), "Count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
```
- [ ] 确认输出 `CUDA: True Count: 2` 且打印出两张 `Tesla T4`（用完记得点击右上角关掉该测试 Session，节省本周 30h 额度）。

### 5. RTX 5060 主力机 WSL2 GPU 直通与 PyTorch（`cu128`）验卡（若在 5060 电脑旁可今晚顺手配好，最迟不晚于 W3 开学前）
1. 在 Windows 侧更新至最新版 **NVIDIA GeForce / Game Ready 驱动**（WSL2 自动透传驱动，**严禁在 WSL2 Ubuntu 里再重装 NVIDIA Linux 驱动**）。
2. 在 5060 电脑的 WSL2 终端验证直通并安装适配 Blackwell (`sm_120`) 的 PyTorch `cu128`：
```bash
nvidia-smi
source ~/.venvs/ai/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python "/mnt/e/刘李宏本科/long long/ai/templates/check_env.py"
```
- [ ] 确认 `check_env.py` 检出 `RTX 5060` 且 `CUDA 矩阵乘法烟雾测试通过`。*(注：Week 1–2 全部在轻薄本 CPU + Kaggle 即可完成，今晚若不在 5060 电脑旁完全不影响明天 Day 1 启动。)*

### 6. （可选）追加快捷指令到 `~/.bashrc`
参考 [指令.txt](../../指令.txt) 第 6 节，可将 `aidir`、`aienv` 与 `newexp` 追加到 `~/.bashrc`（不会与算法目录的 `cpdir`/`newcpp`/`run`/`gpp` 冲突）。

---

## 五、Step 4：内化四条开局铁律与明日预览（睡前 10 分钟通读）

1. **绝不越过切分线（防 Data Leakage）**：一切 `fit`、均值统计、标准化与特征选择，必须发生在 `train_test_split` 之后、并尽量封装在 `sklearn.pipeline.Pipeline` 内。
2. **绝不陷在 TF/Keras 泥潭**：MLCC 的 4 个 Colab 练习跑通看懂即可，明天起自己动手的代码一律使用 `NumPy` + `scikit-learn`（W3 起全面切入 `PyTorch`）。
3. **Phase 0–1 禁用 AI 代写核心代码**：前 12 周亲手写代码并排查 Shape 与梯度报错，建立肌肉记忆；Phase 2 起再让 AI 辅助写单元测试与压测脚本。
4. **40 分钟止损与“只看不跑必废”**：卡壳满 40 分钟用 100 条子样本最小复现定位；任何课程练习跑完必须换 Kaggle 真实数据集重跑一次。
5. **明日 Day 1 预览**：打开 [week1计划.md](../week1计划.md)，完成 MLCC 前置与单元 1（线性回归），并在 WSL 手写 30 行纯 NumPy 梯度下降。

---

## 六、Day 0 验收清单（全部打勾即可收工休息）

- [ ] 5 个立即可用平台账号全部注册就绪，**Kaggle 已通过手机号验证**
- [ ] 6 个核心高频书签已加入浏览器书签栏
- [ ] 已用 `wsl code "/mnt/e/刘李宏本科/long long/ai"` 打开 VS Code 并完成 `~/.venvs/ai` 环境创建
- [ ] 本地运行 `python templates/check_env.py` 与 `python templates/experiment_template.py` 均成功通过
- [ ] 已在 Kaggle Notebook 开启 `GPU T4 x2` 跑通 CUDA 探活并手动关闭测试 Session 省额度
- [ ] 已通读 [实验与避坑本.md](../../实验与避坑本.md) 规范，明确明日 Day 1 作息，早睡蓄力

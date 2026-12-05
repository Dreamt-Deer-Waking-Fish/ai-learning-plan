# Week 1 作战计划（Day 1 – Day 7）

> 对应总计划阶段零第 1 周（详见 [总计划.md](../总计划/总计划.md)）。
> 每日拆分入口：[day0计划.md](./day0/day0计划.md) ｜ [实验与避坑本.md](../实验与避坑本.md) ｜ [指令.md](../指令.md)

---

## 一、本周核心目标与节奏约束

**本周核心目标只有两件事**：
1. **三层算力协同与防泄露纪律落地**：跑通“随身轻薄本 WSL2 (`~/.venvs/ai`) + 云端 Kaggle（2×T4）”工作流与 [experiment_template.py](../templates/experiment_template.py)（RTX 5060 主力机可在今晚或 W3 前配通 `cu128` 直通），树立**先分层切分、再在 `Pipeline` 内拟合预处理、严格先做简单 Baseline** 的第一性工程纪律。
2. **极速直觉破冰（前半段）**：刷完 **Google MLCC（中文版）单元 1–6**、`Problem Framing`（45 分钟）与《Rules of ML》前 15 条，打通 Kaggle `Pandas` 与 `Intermediate ML`（Pipelines & XGBoost），并在周六用 1 个真实二分类数据集完成“Baseline → 特征工程 + XGBoost”端到端验证，同时**坚决不沉迷 TensorFlow/Keras 生态**。

**节奏与纪律**：
- **投入时长**（适配专业课与算法训练并行）：周一至周六 **2 小时/天**（周六小实战 2.5 小时；若时间充裕或假期可加倍扩展），周日 **1–1.5 小时**轻量复盘与休整（严禁周日开新模块或盲目收藏新课程）。
- **单实验止损纪律**：代码/报错卡壳满 **40 分钟**立刻止损（用 100 条子样本最小复现定位）；Colab 跑通后必须切换到本地 WSL 或 Kaggle 真实数据重跑检验，绝不“只看不跑”。

---

## 二、每日 2 小时标准时间切块（可直接套入日常课表）

每天拆成 **4 个带计时器的时间块**，用碎片晚间或整块 2 小时高效推进：

| 时间块 | 时长 | 核心任务 | 执行要求 |
| :--- | :---: | :--- | :--- |
| **Block 1｜复盘与模板热身** | 15–20 分钟 | 闭卷回忆昨日核心概念/指标，或运行 `check_env.py` 与重写小段 `Pipeline` 骨架 | 严禁复制旧脚本；Day 1 可用于收尾 Day 0 遗留环境验证 |
| **Block 2｜一手课程与规则精读** | 40–50 分钟 | 推进当日指定的 Google MLCC 交互单元、`Problem Framing` 或《Rules of ML》条目 | 边看边玩官方交互模拟器（调 LR/阈值看变化），不做无脑摘抄 |
| **Block 3｜动手写码与实验验证** | 45–60 分钟 | 跑通 Colab 练习并在本地 WSL / Kaggle 用纯 NumPy 或 `scikit-learn` 复现实操 | Phase 0–1 期间关闭 AI 代码补全，每次改动只变 1 个变量并记录指标 |
| **Block 4｜费曼记录与 Git 归档** | 15 分钟 | 将今日踩坑、指标对比或关键认知按 6 列记入 [实验与避坑本.md](../实验与避坑本.md) | 写清“原理/指标、踩坑断层、排查信号”，日清日结 |

---

## 三、Day 1 – Day 7 逐日精确执行表

| 日期与总时长 | 今日核心主题与工程避坑 | 指定学习资源与动手任务（含直达链接） | 每日硬检查点（全部打勾才算收工） |
| :--- | :--- | :--- | :--- |
| **Day 1**<br>2 小时<br>（[详案](./day1/day1计划.md)） | **数学工具直觉 + 线性回归与梯度下降**<br>避坑：不从头死啃高数/线代大部头；Colab 练习仅作概念载体 | • **前置速览（20m）**：浏览 MLCC [前置条件与 NumPy/Pandas 极速教程](https://developers.google.com/machine-learning/crash-course/prereqs-and-prework?hl=zh-cn)<br>• **核心单元（45m）**：完成 MLCC 单元 1 [线性回归（中文版）](https://developers.google.com/machine-learning/crash-course?hl=zh-cn)（拖拽学习率观察 MSE 损失发散与收敛）+ 跑通第 1 个 Colab 练习<br>• **本地动手（45m）**：在 WSL 用纯 `NumPy`（约 30 行代码）手写单变量/多变量梯度下降，记录不同 `lr` 下的 Loss 曲线 | 1. 本地 WSL 跑通纯 NumPy 梯度下降并看到 Loss 稳定收敛<br>2. 亲眼观察并理解 `lr` 过大导致 Loss 震荡/NaN 的现象<br>3. 按需向避坑本写入真实踩坑或实验对比记录 |
| **Day 2**<br>2 小时 | **逻辑回归、分类指标与问题定义**<br>避坑：类别不平衡时严禁盲信 Accuracy；区分业务指标与离线指标 | • **核心单元（50m）**：完成 MLCC 单元 2（逻辑回归）与单元 3（分类：混淆矩阵、Precision/Recall、ROC-AUC 与分类阈值权衡）<br>• **Colab 练习（25m）**：跑通 [大米二分类练习 (`binary_classification_rice.ipynb`)](https://colab.research.google.com/github/google/eng-edu/blob/main/ml/cc/exercises/binary_classification_rice.ipynb)（注意体会阈值调整对精确率/召回率的影响）<br>• **思维必修（45m）**：读完 Google [Problem Framing（问题定义）](https://developers.google.com/machine-learning/problem-framing) | 1. 能口述清楚 Precision、Recall、PR-AUC 与 ROC-AUC 的区别及适用场景<br>2. 能判断一个现实需求该建模为分类、回归还是规则启发式<br>3. 跑完 Colab 练习后主动切出 Keras 写法，不背它的 API |
| **Day 3**<br>2 小时 | **数值/类别特征工程 + 工程铁律前 15 条**<br>避坑：严禁先对全量表做归一化/均值填充再切分 | • **核心单元（55m）**：完成 MLCC 单元 4（数值数据：归一化、分桶、离群值处理）与单元 5（类别数据：One-Hot 编码与特征交叉 Feature Cross）<br>• **工业圣经（45m）**：精读 Google [Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml) 规则 **#1 – #15**（Phase 0 启发式基线 & Phase I 端到端极简管线与监控指标）<br>• **本地验证（20m）**：基于 `templates/experiment_template.py` 构造一个有类别+数值列的小数据，对比“错误全量归一化”与 `Pipeline` 的分数差异 | 1. 记住 Rules of ML 核心信条：#1 敢于先上启发式规则、#4 首个模型极简化并打通全链路<br>2. 本地复现并彻底理解 Data Leakage 的危害 |
| **Day 4**<br>2 小时 | **泛化、过拟合、L2 正则与 Kaggle Pandas 实战**<br>避坑：Pandas 链式赋值警告、缺失值统计泄露 | • **核心单元（45m）**：完成 MLCC 单元 6（数据集切分、泛化、过拟合与 L2 正则化）<br>• **Kaggle 实战（60m）**：完成 Kaggle Learn [Pandas](https://www.kaggle.com/learn/pandas) 核心交互练习（`Indexing/Selecting`、`Summary Functions`、`Grouping & Sorting`、`Missing Values`）<br>• **复盘（15m）**：用自己的话梳理 Train / Val / Test 三分法的职责边界 | 1. 完成 Kaggle `Pandas` 核心模块并熟悉 `.loc`/`.iloc`/`groupby`/`fillna`<br>2. 明确 Test 集绝不能用于调参或选特征<br>3. 避坑本新增至少 1 条关于过拟合或缺失处理的记录 |
| **Day 5**<br>2 小时 | **防泄露 `Pipeline`、交叉验证与 XGBoost 入门**<br>避坑：彻底告别 MLCC 的 Keras 写法，切回 `scikit-learn` 工程标准 | • **Kaggle 核心（65m）**：完成 Kaggle Learn [Intermediate ML](https://www.kaggle.com/learn/intermediate-ml) 最精华三节——`Pipelines`、`Cross-Validation` 与 `XGBoost`<br>• **本地重构（45m）**：在 WSL 本地用 `scikit-learn` 的 `ColumnTransformer` + `Pipeline` + `LogisticRegression` 重构一个混合数值/类别特征的分类模板 | 1. 能够不查模板独立写出 `ColumnTransformer`（数值填充+标准化，类别填充+OneHot）并接进 `Pipeline`<br>2. 理解 5-Fold Cross-Validation 相比单次切分的稳定性优势 |
| **Day 6**<br>2.5 小时 | **Week 1 真实数据集端到端小实战**<br>贯彻 `Rules of ML`：先极简 Baseline，再单变量迭代特征工程 | • **实战项目（2h）**：在 Kaggle 选用真实二分类表格数据集（如 **Titanic** 或 **Spaceship Titanic**），新建 Notebook 按严格纪律执行：<br>  ① 固定 `seed=42` 执行 `StratifiedKFold` / 分层切分<br>  ② **Baseline 1**：`DummyClassifier` + 极简 `LogisticRegression` 记录 Val ROC-AUC / Accuracy<br>  ③ **迭代 2**：加入 2–3 个领域特征构造 + 换用 `XGBoost`，每次只改 1 个变量并记录指标<br>• **整理输出（30m）**：写出 1 份简洁的 `Week1_Baseline_vs_XGBoost` 实验对比表（存为 Markdown 或 Notebook 结论） | 1. **真实数据集端到端跑通**且零 Data Leakage<br>2. 必须产出明确的 `Baseline → 特征工程 → XGBoost` 指标前后对比表<br>3. 切勿在提交前用测试集反推特征 |
| **Day 7**<br>1–1.5 小时 | **费曼避坑本补全 + W1 验收 + 强制休整**<br>严禁周日狂刷 W2 新内容，保护大脑带宽 | • **归档补漏（45m）**：补全本周所有实验的《实验与避坑本》条目（本周累计 ≥ 5 条完整费曼三问），提交本周本地实验代码到 Git<br>• **闭卷自测（30m）**：对照下方“W1 底线通关验收”逐条打勾；遮住《避坑本》第 5 列口述排查信号 | 1. 避坑本无残缺空行，本周 ≥ 5 条有效条目<br>2. 满足下方至少 4/5 条通关标准<br>3. 彻底离屏休息半天，备战 **W2（MLCC 7–12 + Tuning Playbook + Phase 0 收官）** |

---

## 四、本周每日打卡追踪与工程防坑速查

### 每日完成进度勾选

- [ ] **Day 0**：5 个核心账号 + 6 书签 + 本地 WSL `uv` 环境 + Kaggle 2×T4 探活（[day0计划.md](./day0/day0计划.md)）
- [ ] **Day 1**：MLCC 前置 & 单元 1 + 本地纯 NumPy 手写梯度下降跑通
- [ ] **Day 2**：MLCC 单元 2–3 + 大米二分类 Colab + `Problem Framing`
- [ ] **Day 3**：MLCC 单元 4–5 + `Rules of ML` #1–#15 + 本地验证 Data Leakage 对比
- [ ] **Day 4**：MLCC 单元 6 + Kaggle `Pandas` 核心练习
- [ ] **Day 5**：Kaggle `Intermediate ML`（Pipelines / CV / XGBoost）+ `ColumnTransformer` 本地重构
- [ ] **Day 6**：Kaggle 真实表格数据集端到端实战（含 Baseline vs 迭代对比表）
- [ ] **Day 7**：《实验与避坑本》补全（≥ 5 条）+ W1 验收打分 + 半天离屏休整

### 本周高频避坑速查（写代码前必扫一眼）

1. **Data Leakage 第一铁律**：`StandardScaler`、`SimpleImputer`、`OneHotEncoder` 的 `.fit()` **绝对只能看见训练集 `X_train`**，统一封装在 `sklearn.pipeline.Pipeline` 中，禁止手动先全局标准化再 `train_test_split`。
2. **评估指标避坑**：遇到正负样本不平衡（如 9:1），`Accuracy = 90%` 可能是全猜负类的废模型；优先看 **ROC-AUC**、**PR-AUC** 与 **Confusion Matrix（Precision/Recall）**。
3. **WSL 跨盘性能避坑**：在 Windows + WSL 下，绝对不要把 Python 虚拟环境建在 `/mnt/e/...` 里，必须放在 Linux 原生目录 `~/.venvs/ai`。
4. **框架切换纪律**：MLCC 里的 4 个 Colab 练习用的是 `Keras 3 / TensorFlow`，本周**只借它看懂概念与流程**，自己的代码练习一律用 `NumPy` 和 `scikit-learn`，W3 起全面切入 `PyTorch`。
5. **Cloud Session 避坑**：在 Colab / Kaggle 交互界面闲置约 20 分钟可能断开；跑长实验务必把核心结果写进文件或使用 Kaggle `Save & Run All` 后台提交。

---

## 五、第 1 周底线通关验收（Day 7 晚对照打分）

> 周日晚上逐条自检：**5 条至少过 4 条**即可按计划进入 W2（MLCC 7–12 + 《Deep Learning Tuning Playbook》+ Phase 0 最终项目收官）；若有 **2 条及以上未达标**，下周优先用 2 天补齐薄弱项。

- [ ] **1. 双栈工具链畅通**：本地 WSL `~/.venvs/ai` 运行 [check_env.py](../templates/check_env.py) 与 [experiment_template.py](../templates/experiment_template.py) 全绿通过，且已在 Kaggle Notebook 验证过 `GPU T4 x2` 可用。
- [ ] **2. MLCC 前半程与问题定义通关**：完成 MLCC 单元 1–6、`Problem Framing` 与 `Rules of ML` #1–#15，能清晰解释线性/逻辑回归、L2 正则、Precision/Recall/ROC-AUC 与防泄露切分。
- [ ] **3. 独立写出防泄露 Pipeline**：能不看旧文件写出 `ColumnTransformer` + `Pipeline` 完成数值/类别预处理并接入交叉验证与 `XGBoost`。
- [ ] **4. 真实数据集对比交付**：在 Kaggle 真实表格二分类集完成一次“极简 Baseline → 特征工程 + XGBoost”端到端实验，输出量化对比表格。
- [ ] **5. 避坑本启动**：[实验与避坑本.md](../实验与避坑本.md) 至少沉淀 **5 条高质量“费曼三问”记录**，无只贴截图现象。

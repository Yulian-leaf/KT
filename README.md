# IICE_PKT：融合代码嵌入的编程题知识追踪（Knowledge Tracing）

本项目是一个教育数据挖掘/知识追踪方向的研究代码仓库，核心目标是：**在编程练习场景下，结合题目结构表示（PEBG 等）与学生代码表示（CodeBERT/Roberta 代码嵌入），建模学生随时间的学习轨迹，并预测其在后续题目上的表现**。

项目包含：数据预处理、代码模型 MLM 预训练与微调、特征导出（转为序列化 pkl 数据集）、以及 IICE_PKT 模型的交叉验证训练与评测；同时保留了多个知识追踪基线模型（DKT、DKVMN、AKT、EKT/QIKT 等）与对应 checkpoint。

> 注意：仓库中部分脚本使用了作者机器上的绝对路径（如 `/data/YCH/...`）。在本地复现时需要将这些路径改为你自己的数据/模型目录，或改写为相对路径。

---

## 目录结构概览

- `IICE_PKT/`
  - IICE_PKT 主模型与训练脚本（5 折交叉验证）
  - `IICE_PKT_dataset.py`：读取序列化后的训练数据（pkl）
  - `IICE_PKT_model_only_og.py`：PDKT/IICE_PKT 模型结构（融合题目嵌入 + 代码嵌入，含衰减注意力）

- `process/`：数据与表示学习流水线（从原始数据到可训练 pkl）
  - `1-pre-process/`：预处理与构建监督数据（如代码-标签等）
  - `2-mlm-part/`：对 CodeBERT/Roberta 做 MLM 继续预训练（`mlm_train.py`）
  - `3-finetuning/`：在监督任务上微调编码器/分类头（示例：`codeemb/3fc_spiltdataset_bottleneck.py`）
  - `4-end_process(model2pkl)/`：把训练好的 encoder 用于导出 embedding/组装最终序列数据集（pkl）

- `baseline_model/`：多种知识追踪基线方法及训练脚本

- `basemodel_checkpoint/`：基线模型保存的 checkpoint（按 fold 划分）

- `*.csv`（如 `bothauc_summary.csv` 等）：实验结果汇总文件（常见为 AUC/ACC 等指标的统计）

---

## IICE_PKT 数据格式（关键）

IICE_PKT 的训练脚本通常读取一个 **pkl 格式的数据集**（由 `process/4-end_process(model2pkl)/` 导出），其每条样本对应一个学生（或学生分段后的序列），包含如下字段（见 `IICE_PKT/IICE_PKT_dataset.py`）：

- `student_id`：学生标识（字符串）
- `problem_proj_id`：长度 200 的题目 id 序列（Tensor/可索引）
- `problem_pebg_emb`：题目结构/图嵌入序列，形状约为 `200 × 128`
- `topic_emb`：题目主题嵌入序列，形状约为 `200 × 768`（部分版本会使用）
- `code_emb`：代码嵌入序列，形状约为 `200 × 768`
- `mask`：padding mask（长度 200 的 bool Tensor，True 表示 padding）
- `score`：得分/标签序列（长度 200）

### 模型输出与评测

`IICE_PKT/IICE_PKT_5_flod_train_codeemb.py` 中会对每个时间步输出 logits，并按 `problem_proj_id` 从 logits 的最后一维中取对应题目的预测值，再计算：
- `AUC`（roc_auc_score）
- `ACC`
- `RMSE`
- `MAE`

---

## 快速开始（建议流程）

### 1）安装环境

项目主要基于 PyTorch + Transformers + sklearn + pandas/numpy。

- 若你希望尽量复现作者环境：

```bash
pip install -r baseline_model/requirements.txt
```

> 该 requirements 较大，可能包含与你当前实验无关的依赖；若你只跑 IICE_PKT/代码微调，通常只需安装 `torch`、`transformers`、`datasets`、`scikit-learn`、`pandas`、`numpy`、`tqdm`、`munch` 等。

### 2）跑主流程（入口）

仓库根目录提供了一个批量执行脚本：

```bash
python run.py
```

它会依次调用后处理与 IICE_PKT 训练。

> 注意：`run.py` 里目前是 Linux 绝对路径（如 `/data/YCH/...`），在本仓库目录下实际对应的脚本位于：
> - `process/4-end_process(model2pkl)/old/fc3_load/end_process_codeemb_dev_yx copy.py`（名称与 run.py 中不同）
> - `IICE_PKT/IICE_PKT_5_flod_train_codeemb.py`
> 
> 建议你在本地复现时直接运行上述相对路径脚本，或先把 `run.py` 的路径改成本机路径。

### 3）单独训练 IICE_PKT（推荐）

```bash
python IICE_PKT/IICE_PKT_5_flod_train_codeemb.py
```

该脚本内部会读取 `configs.data_path` 指向的数据集 pkl，并进行交叉验证训练与指标输出。

---

## 表示学习流水线（process/）

项目把“从原始数据到 IICE_PKT 可训练数据”的工作拆成了四段：

1. 预处理（`process/1-pre-process/`）
   - 构建训练用的 csv/txt、题目映射、PEBG 相关字段等

2. MLM 继续预训练（`process/2-mlm-part/mlm_train.py`）
   - 对 codebert/roberta 的 tokenizer+encoder 做 masked language modeling
   - 产出目录示例：`plcodebert-mlm-{mlmtrain}`

3. 监督微调（`process/3-finetuning/`）
   - 以分类任务形式微调编码器（可包含额外 FC 头）
   - 脚本通常会在 `process_3to_finetuninged_model/...` 下保存 `best_model`

4. 导出 embedding 并组装序列数据集（`process/4-end_process(model2pkl)/`）
   - 加载 finetune 后的模型，为每条记录编码，最终生成 IICE_PKT 用的 pkl 数据集

---

## 基线模型（baseline_model/）

`baseline_model/` 目录下包含多个经典知识追踪/序列建模方法的训练脚本（如 DKT、DKVMN、AKT、EKT/QIKT、PNN 等），并在 `basemodel_checkpoint/` 中保存了按 fold 划分的 checkpoint，可用于对照实验。

---

## 常见问题

- **Q：为什么脚本里都是 `/data/YCH/...`？**
  - A：这是作者实验环境的路径约定。你需要把数据与模型路径改为自己的本地路径（或统一在脚本顶部集中配置）。

- **Q：我应该先跑哪一步？**
  - A：如果你已经有 IICE_PKT 所需的序列化 pkl（包含 `student_id/problem_pebg_emb/code_emb/mask/score` 等），直接跑 `IICE_PKT/IICE_PKT_5_flod_train_codeemb.py`。否则按 `process/` 的 1→4 顺序生成数据。

- **Q：序列长度为什么是 200？**
  - A：代码里普遍采用最大长度 200 的序列（超长截断，不足 padding+mask），与知识追踪常见设置一致。

---

## 引用/备注

该仓库用于科研实验复现与对比。若你准备对外发布结果，建议在论文/报告中说明：数据来源、预处理规则、标签二值化方式（如 `Score_y >= 2`）、以及训练/评测的交叉验证划分方式。

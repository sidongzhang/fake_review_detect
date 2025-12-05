# 虚假评论检测 - Top 11 解决方案 (Macro F1: 0.6528)

本仓库包含了复现虚假评论检测任务最佳成绩的完整代码。该方案采用 **Stacking 集成学习** 策略，融合了三个基于 Transformer 的模型，并使用 **逻辑回归 (Logistic Regression)** 作为元模型，最后配合精确的 **阈值校准** 技术。


## 🛠️ 环境要求
- Python 3.8+
- PyTorch (建议使用 CUDA 加速)
- Transformers
- Scikit-learn
- Pandas, Numpy, Tqdm

## 🚀 复现步骤

请严格按照以下顺序执行脚本，以复现最终提交文件。

### 第一步：训练基模型 (Base Models)
我们需要训练三个不同架构的模型，以保证集成时的多样性。

1.  **训练 DeBERTa-v3-Large (主力模型)**
    ```bash
    python train_large.py
    ```
    *产出*: `checkpoints_large/large_model.pt`

2.  **训练 RoBERTa-Large (辅助模型)**
    ```bash
    python train_roberta_large.py
    ```
    *产出*: `checkpoints_roberta/roberta_large.pt`

3.  **训练 DeBERTa-v3-Base (辅助模型)**
    ```bash
    python train_advanced.py
    ```
    *产出*: `checkpoints_advanced/model_b.pt`

### 第二步：Stacking 集成 (Ensemble)
使用训练好的 Checkpoint 生成预测结果，并使用逻辑回归进行融合。

```bash
python stacking_ensemble.py
```
*   **输入**: 第一步生成的 3 个模型权重文件。
*   **流程**: 
    1. 生成验证集的预测概率（用于训练元模型）。
    2. 生成测试集的预测概率。
    3. 训练逻辑回归元模型，自动学习各模型的最佳权重。
    4. 预测测试集的最终概率。
*   **产出**: `submission_stacking_probs.csv` (原始概率文件)

### 第三步：阈值校准 (Calibration)
应用最优的类别分布阈值（Fake 比例锁定为 15.3%），以最大化 Macro F1 分数。

```bash
python calibrate_final.py
```
*   **输入**: `submission_stacking_probs.csv`
*   **流程**: 对概率进行排序，将前 15.3% 的样本预测为 "Fake"，其余为 "Real"。
*   **产出**: `submission_calibrated_15.3.csv`

## 📂 最终提交
文件 **`submission_calibrated_15.3.csv`** 即为最终生成的提交文件。

---
**注意**: 运行脚本前，请确保所有数据文件 (`train_data.csv`, `val_data.csv`, `test_data.csv`) 都已放置在 `./data` 目录下。

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a research project focused on **IICE_PKT** (Integrated Code Embedding and Problem Knowledge Tracing), an educational data mining system that uses deep learning to predict student performance on programming exercises. The project combines multiple neural network architectures and embedding techniques to model student learning trajectories in programming education.

## Key Commands

### Running the Main Pipeline
```bash
python run.py
```
This executes the full training pipeline including:
- IICE_PKT 5-fold cross-validation training with code embeddings
- End processing for model evaluation and result generation

### Individual Model Training
```bash
# Train IICE_PKT model with code embeddings
python IICE_PKT/IICE_PKT_5_flod_train_codeemb.py

# Train PNN pretraining component
python IICE_PKT/pnn_pretrain.py

# Process model to pickle format for evaluation
python process/4-end_process/model2pkl/end_process_codeemb_dev_yx.py
```

### Development and Data Analysis
```bash
# Launch Jupyter for data exploration
jupyter notebook look_up.ipynb
```

## Project Architecture

### Core Components

1. **IICE_PKT Model** (`IICE_PKT/`)
   - **PDKT (Problem-Code Knowledge Tracing)**: Main neural architecture combining:
     - Problem embeddings (PEBG - Problem-Exercise-Behavior-Graph)
     - Code embeddings (from CodeBERT)
     - Dual GRU networks for sequential processing
     - Attention mechanism with exponential decay
   - **5-fold cross-validation**: Standard evaluation protocol

2. **Data Processing Pipeline** (`process_*/`)
   - `process_1to_data/`: Raw data preprocessing and student response segmentation
   - `process_2to_onlymlm_model/`: Masked Language Model pretraining setup
   - `process_3to_finetuninged_model/`: Fine-tuning CodeBERT on educational data
   - `process_4to_endpkl_model/`: Converting trained models to pickle format for evaluation

3. **Legacy Code** (`z-total_old/`)
   - Contains previous iterations and baseline models:
     - DKT (Deep Knowledge Tracing)
     - AKT (Attention Knowledge Tracing)
     - EKT (Exercise Knowledge Tracing)
     - QIKT variants

### Key Data Structures

- **Student Response Sequences**: Maximum length 200, padded/truncated as needed
- **Embedding Dimensions**:
  - Code embeddings: 768-dimensional (CodeBERT base)
  - Problem embeddings: 128-dimensional (PEBG)
  - Topic embeddings: 768-dimensional
- **Input Format**: Each training sample contains:
  - `problem_proj_id`: Problem identifiers
  - `problem_pebg_emb`: Problem embeddings (200×128)
  - `topic_emb`: Topic embeddings (200×768)
  - `code_emb`: Code embeddings (200×768)
  - `mask`: Boolean padding mask (200×1)
  - `score`: Performance scores (200×1)

### Model Training Details

- **Framework**: PyTorch 2.0.1 with CUDA support
- **Training Protocol**: 100 epochs max with early stopping (patience=10)
- **Evaluation Metrics**: Accuracy, AUC, MSE, MAE
- **Cross-validation**: 5-fold stratified by students
- **Loss Function**: Binary cross-entropy with AUC optimization

### Dependencies

Core ML stack includes:
- PyTorch 2.0.1 (with CUDA)
- Transformers 4.46.3 (for CodeBERT)
- Pandas 1.5.3, NumPy 1.22.1
- scikit-learn 0.24.2
- Jupyter notebook environment for data analysis

### File Organization

- `/related_data/`: Processed datasets and training logs
- `/result/`: Model outputs and evaluation results
- Training logs follow format: `pnn_training.txt` (contains epoch-by-epoch metrics)
- Model checkpoints saved with best validation AUC

### Development Notes

- Most experiments use sequence length of 200 with dynamic padding
- The project supports both code-only and multi-modal (code + problem text) approaches
- GPU acceleration is essential - training expects CUDA availability
- Data preprocessing is extensive - use existing pickle files rather than reprocessing raw data
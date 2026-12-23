# 🧬 Protein Secondary Structure Prediction (Q8 & Q3)

A PyTorch-based multi-task sequence-to-sequence deep learning solution for predicting **8-state (Q8 / `sst8`)** and **3-state (Q3 / `sst3`)** protein secondary structures from raw amino acid sequences.

Built for the **Protein Secondary Structure Prediction (`sep-25-dl-gen-ai-nppe-2`)** Kaggle competition, with full experiment tracking via **TrackIO** on Hugging Face Spaces.

---

## 📌 Overview

Predicting the secondary structure of proteins (helices, sheets, and loops) is a foundational problem in computational biology. Given an input peptide sequence of length $L$ (e.g., `"ACDEFGHIK"`), the goal is to predict two aligned structural sequences of the same length $L$:

- **Q8 (`sst8`)**: Eight-state DSSP secondary structure labels (`H`, `G`, `I`, `E`, `B`, `T`, `S`, `C`)
- **Q3 (`sst3`)**: Simplified three-state secondary structure labels (`H`, `E`, `C`)

### Evaluation Metric
Models are evaluated using the **Harmonic Mean** of the Macro F1 scores for Q8 and Q3 (ignoring padding tokens):

$$\text{Final Score} = \frac{2 \times \text{F1}_{Q8} \times \text{F1}_{Q3}}{\text{F1}_{Q8} + \text{F1}_{Q3}}$$

---

## 🏗️ Model Architectures & Iterative Progression

This project progresses from baseline recurrent models to a custom **Multi-Scale CNN + Bi-LSTM Hierarchical Architecture** with Focal Loss and sequence masking augmentation.

### 1. Baseline Bidirectional Sequence Models (`BiRNN_Model` & `BiLSTM_Model`)
- **Embedding Layer**: Maps 22 amino acid tokens (`<PAD>`, `*`, and 20 standard amino acids) into 128-dimensional dense vectors with `Dropout(0.5)`.
- **Recurrent Backbone**: 2-layer Bidirectional LSTM (`hidden_dim=256`, inter-layer `Dropout(0.4)`) using PyTorch's `pack_padded_sequence` and `pad_packed_sequence` for efficient variable-length processing.
- **Dual Output Heads**: Parallel linear layers projecting the concatenated bidirectional hidden states (`hidden_dim * 2`) to Q8 and Q3 logits.
- **Training**: 20 epochs, `CrossEntropyLoss(ignore_index=0)`, `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), and gradient clipping (`1.0`).

### 2. Multi-Scale Hierarchical Model (`MultiScale_Hierarchical_Model`)
To capture both local structural motifs and long-range sequence dependencies—while exploiting the biological hierarchy between Q3 and Q8—an upgraded architecture was built:
- **Multi-Scale 1D CNN Block**: Four parallel 1D convolutional branches with kernel sizes `k = 1, 3, 5, 7` (each outputting `hidden_dim // 4` channels) concatenated into a `512`-channel feature map, followed by `BatchNorm1d` and `ReLU`.
- **Deep Bi-LSTM Backbone**: 3-layer Bidirectional LSTM (`embed_dim=256`, `hidden_dim=512`, `Dropout(0.4)`).
- **Hierarchical Prediction Heads**:
  1. Predicts coarse-grained **Q3 logits** from the Bi-LSTM representations.
  2. Concatenates the **Q3 logits** with the Bi-LSTM hidden states (`hidden_dim * 2 + q3_classes`) and feeds them into the **Q8 MLP head** to guide fine-grained 8-state classification.
- **Focal Loss ($\gamma = 2$)**: Replaces standard Cross-Entropy to address class imbalance across rare secondary structure states (such as `G`, `I`, and `B`).
- **Optimization**: `AdamW` (`lr=1e-3`, `weight_decay=1e-3`) paired with `ReduceLROnPlateau` scheduling on the validation Harmonic Mean F1 score.

### 3. Data Augmentation (`Augmented` Run)
- **Random Token Masking (`MASK_PROB = 0.15`)**: Applied dynamically in `collate_fn_augmented` during training. Randomly replaces 15% of amino acid tokens with the mask token (`*`), forcing the model to rely on surrounding contextual motifs and reducing overfitting.
- Validation and test sets remain unaugmented for unbiased evaluation.

---

## 🛠️ Data Pipeline

- **Vocabularies**:
  - `AA_VOCAB`: 22 tokens (`<PAD>: 0`, `*: 1`, 20 standard amino acids)
  - `Q8_VOCAB`: 9 tokens (`<PAD>: 0`, `H, G, I, E, B, T, S, C`)
  - `Q3_VOCAB`: 4 tokens (`<PAD>: 0`, `H, E, C`)
- **Split**: 80% Training / 20% Validation (`torch.utils.data.random_split`).
- **Dynamic Padding & Packing**: Custom `collate_fn` sorts each batch by sequence length in descending order and pads to the longest sequence in the batch.

---

## 📊 Experiment Tracking & Results

All training runs, losses, learning rates, and validation metrics are logged to **TrackIO** on Hugging Face Spaces:
- **Project**: `25-t3-nppe2`
- **Space ID**: `AadityaJha121/dl-genai-nppe2`

| Run Name | Architecture | Loss Function | Augmentation | Epochs | Val Q8 F1 | Val Q3 F1 | Harmonic Mean |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `RNN` | 2-Layer Bi-LSTM (Baseline) | Cross-Entropy | None | 20 | *TBD* | *TBD* | *TBD* |
| `Bi-LSTM` | 2-Layer Bi-LSTM | Cross-Entropy | None | 20 | *TBD* | *TBD* | *TBD* |
| `MultiClass` | Multi-Scale CNN + 3-Layer Bi-LSTM + Hierarchical Heads | Focal Loss ($\gamma=2$) | None | 30 | *TBD* | *TBD* | *TBD* |
| `Augmented` | Multi-Scale CNN + 3-Layer Bi-LSTM + Hierarchical Heads | Focal Loss ($\gamma=2$) | 15% Token Masking | 30 | *TBD* | *TBD* | *TBD* |

*(Update the `TBD` columns with your final TrackIO / Kaggle leaderboard scores.)*

---

## 🚀 Getting Started

### Prerequisites
- Python 3.11+
- PyTorch (with CUDA recommended)
- `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `trackio`, `huggingface_hub`

```bash
pip install torch pandas numpy scikit-learn matplotlib trackio huggingface_hub
```

### Dataset Setup
Download the competition dataset (`train.csv`, `test.csv`) from Kaggle (`sep-25-dl-gen-ai-nppe-2`) and place it in `/kaggle/input/sep-25-dl-gen-ai-nppe-2/` (or update `train_path` and `test_path` in the notebook).

### Running Training & Inference
1. Set your Hugging Face token (`HF_TOKEN`) for TrackIO logging.
2. Run the notebook cells sequentially to train the baseline and multi-scale hierarchical models.
3. The best model weights are saved as:
   - `bi_lstm_model.pth`
   - `multiscale_best.pth`
   - `augmented_best.pth`
4. Run the inference cell to generate the final Kaggle submission file (`submission_augmented.csv` / `submission.csv`).

---

## 📁 Repository Structure

```text
├── notebook.ipynb              # Main Kaggle training & inference notebook
├── README.md                   # Project documentation
├── bi_lstm_model.pth           # Saved Bi-LSTM baseline weights
├── multiscale_best.pth         # Saved Multi-Scale Hierarchical model weights
├── augmented_best.pth          # Saved Augmented Multi-Scale model weights
└── submission_augmented.csv    # Final Kaggle submission file
```

---

## 📜 License

This project is open-source and available under the MIT License.

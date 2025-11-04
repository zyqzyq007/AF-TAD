# AF-TAD: Transformer-based Multivariate Time Series Anomaly Detection Model

AF-TAD (Adaptive Fusion Transformer for Time Series Anomaly Detection) is a deep anomaly detection model based on the Transformer architecture, specifically designed for multivariate time series anomaly detection. Building upon the traditional Transformer architecture, the model introduces innovative techniques such as bottleneck structure, multi-scale feature fusion, cross-dimensional attention mechanisms, and global trend information fusion, significantly improving anomaly detection performance.

## Model Features

### Core Architecture
- **Transformer Encoder-Decoder Structure**: Uses standard Transformer architecture for sequence modeling
- **Bottleneck Scaling Structure**: Enhances model expressiveness through feature dimension scaling (scale=16)
- **Multi-scale Feature Fusion**: Integrates multiple sensor data types such as rotation speed and overload
- **Cross-dimensional Attention Mechanism**: Fuses information from different feature dimensions through cross-dimensional attention layers
- **Global Trend Information Fusion**: Utilizes long-window (5000 time steps) global trends to assist anomaly detection
- **Conditional Encoding**: Supports conditional encoding of flight information, adapting to data characteristics of different flight missions

### Key Innovations

1. **Multi-source Data Fusion**:
   - Main sensor data (6-dimensional features)
   - Rotation speed data (2-dimensional)
   - Overload data (3-dimensional)
   - Global trend information
   - Flight identification information

2. **Intelligent Score Scaling**:
   - Adaptive anomaly score scaling strategy
   - Significantly improves separation between normal and anomalous samples
   - Ablation experiments verify that score scaling contributes the most to performance improvement

3. **Multi-scale Aggregation**:
   - Uses enhanced multi-scale aggregation function (enhanced_multiscale_aggregation)
   - Captures patterns at different time scales

## Installation

### Requirements
- Python 3.7 or higher
- CUDA-supported GPU (recommended)

### Installation Steps

1. Install PyTorch (choose according to your CUDA version):
```bash
pip3 install torch==1.8.1+cpu torchvision==0.9.1+cpu torchaudio===0.8.1 -f https://download.pytorch.org/whl/torch_stable.html
# Or use GPU version
pip3 install torch==1.8.1+cu111 torchvision==0.9.1+cu111 torchaudio===0.8.1 -f https://download.pytorch.org/whl/torch_stable.html
```

2. Install other dependencies:
```bash
pip3 install -r requirements.txt
```

## Dataset Preprocessing

### Standard Datasets
For standard datasets (SMAP, MSL, SWaT, WADI, SMD, MSDS, UCR, MBA, NAB), use the following command for preprocessing:
```bash
python3 preprocess.py SMAP MSL SWaT WADI SMD MSDS UCR MBA NAB
```

### Custom Datasets (YL Series)
For custom datasets (YL4, YL5, etc.), you need to:
1. Place preprocessed data in the `processed/` directory
2. Add dataset parameter configuration in `src/constants.py`

## Usage

### Basic Training and Testing

#### Training the Model
```bash
python main.py --model TransformerBasicBottleneckScaling0504 --dataset YL4 --retrain --seed 2025
```
Note: The code uses `TransformerBasicBottleneckScaling0504` as the model class name, which is the AF-TAD model.

#### Testing the Model (Using Pre-trained Model)
```bash
python main.py --model TransformerBasicBottleneckScaling0504 --dataset YL4 --test
```

### Parameter Description

- `--model`: Model name, options include:
  - `TransformerBasicBottleneckScaling0504` (AF-TAD main model)
  - `TransformerBasicBottleneckScaling0504_NoEmbedding` (AF-TAD without embedding version)
  - `TransformerBasicBottleneckScaling0504_Noglobal` (AF-TAD without global trend version)
  - `TransformerBasicBottleneckScaling0504_Nocondition` (AF-TAD without conditional encoding version)
  - `TransformerBasicBottleneckScaling0504_Nomutiwindow` (AF-TAD without multi-window version)
  - Other baseline models: `TranAD`, `USAD`, `OmniAnomaly`, `GDN`, `MAD_GAN`, `MTAD_GAT`, `MSCRED`, `LSTM_AD`

- `--dataset`: Dataset name, such as `YL4`, `YL5`, `SMAP`, `MSL`, `SMD`, etc.

- `--retrain`: Retrain the model (even if checkpoints exist)

- `--test`: Test mode only (uses saved model)

- `--seed`: Random seed for result reproducibility

- `--less`: Use 20% of training data (for quick experiments)

### Multi-seed Runs

Use the `main_seed_runs.py` script for multi-seed experiments:
```bash
python main_seed_runs.py \
  --dataset YL4 \
  --models TransformerBasicBottleneckScaling0504 USAD OmniAnomaly TranAD \
  --epochs 20 \
  --seeds 2023 2024 2025
```
Note: The code uses `TransformerBasicBottleneckScaling0504` as the model class name for AF-TAD.

### Cross-validation

Use `main_crossval.py` for cross-validation:
```bash
python main_crossval.py \
  --dataset YL4 \
  --models TransformerBasicBottleneckScaling0504 \
  --epochs 20
```
Note: The code uses `TransformerBasicBottleneckScaling0504` as the model class name for AF-TAD.

## Model Output

The model outputs the following metrics after training and testing:

- **F1 Score**: Comprehensive evaluation metric
- **Precision**: Precision rate
- **Recall**: Recall rate
- **ROC-AUC**: Area under ROC curve
- **F1@K-AUC**: Top-K based F1 score AUC
- **Hit@100%**: Hit rate for top 100% anomalous samples
- **Hit@150%**: Hit rate for top 150% anomalous samples
- **NDCG@100%**: Normalized Discounted Cumulative Gain (100%)
- **NDCG@150%**: Normalized Discounted Cumulative Gain (150%)
- **TP/TN/FP/FN**: Confusion matrix metrics

### Example Output
```
Testing AF-TAD (TransformerBasicBottleneckScaling0504) on YL4
{'FN': 0,
 'FP': 182,
 'Hit@100%': 1.0,
 'Hit@150%': 1.0,
 'NDCG@100%': 0.9999999999999999,
 'NDCG@150%': 0.9999999999999999,
 'TN': 7575,
 'TP': 748,
 'f1': 0.8915325929177795,
 'precision': 0.8043010666204187,
 'recall': 0.9999999866310163,
 'threshold': 0.16133320075167037}
```

## Model Architecture Details

### AF-TAD (TransformerBasicBottleneckScaling0504)

AF-TAD is the core model of the project, with main components including:

1. **Input Processing Layer**:
   - Linear layers map input features to high-dimensional space (`n_feats * scale`)
   - Processes multi-source data (main data, rotation speed, overload)

2. **Positional Encoding and Conditional Encoding**:
   - Positional encoding: Captures temporal information in sequences
   - Conditional encoding: Integrates flight identification information

3. **Transformer Encoder**:
   - Multi-head self-attention mechanism
   - Feed-forward neural network
   - Residual connections and layer normalization

4. **Cross-dimensional Attention Layer**:
   - Fuses attention information from rotation speed and overload data
   - Enhances model understanding of multi-source data

5. **Global Trend Fusion**:
   - Uses long-window (5000 steps) global trends
   - Fuses into encoder output through addition

6. **Multi-scale Aggregation**:
   - Enhanced multi-scale aggregation function
   - Extracts features at different time scales

7. **Transformer Decoder**:
   - Self-attention mechanism
   - Encoder-decoder attention
   - Generates reconstruction output

8. **Output Layer**:
   - Linear layer maps high-dimensional features back to original dimensions
   - Sigmoid activation function

## Ablation Studies

The project includes multiple ablation study variants to verify the contribution of each component:

- **NoEmbedding**: Removes conditional encoding
- **Noglobal**: Removes global trend information
- **Nocondition**: Removes conditional encoding
- **Nomutiwindow**: Removes multi-window processing

For detailed ablation study analysis, please refer to `ABLATION_ANALYSIS.md`.

## Hyperparameter Tuning

For hyperparameter tuning instructions, please refer to `HYPERPARAMETER_TUNING.md`.

## Results Analysis

### Performance Advantages

According to experimental results, the AF-TAD model performs excellently on multiple datasets:

- **High F1 Score**: Achieves approximately 0.96 on the YL4 dataset
- **High Recall**: Effectively detects most anomalous samples
- **Low False Positive Rate**: Significantly reduces false positives through score scaling strategy

### Computational Efficiency

- **Training Time**: Approximately 515 seconds (8.6 minutes)
- **Testing Time**: Approximately 14 seconds
- **Total Time**: Approximately 530 seconds (8.8 minutes)

## File Structure

```
TranAD-main-single/
├── main.py                      # Main training and testing script
├── main_crossval.py             # Cross-validation script
├── main_seed_runs.py            # Multi-seed run script
├── preprocess.py                # Data preprocessing script
├── src/                         # Source code directory
│   ├── models.py               # Model definitions
│   ├── constants.py            # Constant configurations
│   ├── utils.py                # Utility functions
│   └── ...
├── processed/                   # Preprocessed data
├── checkpoints/                 # Model checkpoints
├── results/                     # Experimental results
├── logs/                        # Log files
└── requirements.txt             # Dependency list
```

## Adding New Datasets

To add a new dataset, follow these steps:

1. **Data Preparation**:
   - Place preprocessed data in the `processed/<dataset_name>/` directory
   - Requires three files: `train.npy`, `test.npy`, `labels.npy`

2. **Parameter Configuration**:
   - Add dataset-specific threshold parameters and hyperparameters in `src/constants.py`
   - Add threshold configuration in the `lm_d` dictionary
   - Add learning rate configuration in the `lr_d` dictionary

3. **Note**:
   - If modifying feature dimensions (`feats`), you need to update related parameters in the model definition simultaneously

## Troubleshooting

For common issues, please refer to `TROUBLESHOOTING.md`.

## License

This project uses the BSD-3-Clause license.

## Citation

If you use this project, please cite the relevant paper (if available) or acknowledge this project.

## Contact

For questions or suggestions, please contact via GitHub Issues.

---

**Note**: The AF-TAD model is based on the Transformer architecture and is specifically designed for multivariate time series anomaly detection. Compared to the traditional TranAD model, AF-TAD has made multiple innovations in architecture design, feature fusion, and anomaly score processing, significantly improving anomaly detection performance.

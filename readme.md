# MNIST Handwritten Digit Classification - CNN Hyperparameter Investigation

A comprehensive deep learning project that investigates the effects of different hyperparameters on Convolutional Neural Network (CNN) performance for handwritten digit classification using the MNIST dataset.

## 📋 Project Overview

This project systematically explores how various hyperparameters affect CNN model performance:
- **Model Architecture**: Different numbers of convolutional and dense layers
- **Learning Rate**: Impact of different learning rates (0.001, 0.01, 0.1)
- **Training Epochs**: Effect of training duration on model performance and overfitting
- **Model Complexity**: Comparison of simple, baseline, complex, and very complex architectures

## 🎯 Objectives

- Investigate the relationship between model complexity and performance
- Identify optimal hyperparameters for MNIST classification
- Analyze overfitting patterns across different model architectures
- Understand when increasing layers/epochs improves or degrades performance

## 🏗️ Model Architectures

The project tests four different CNN architectures:

1. **Simple Model**: 1 Conv2D layer (16 filters) + 1 Dense layer (50 neurons)
2. **Baseline Model**: 3 Conv2D layers (32, 64, 64 filters) + 2 Dense layers (100, 10 neurons)
3. **Complex Model**: 5 Conv2D layers (32, 32, 64, 64, 128 filters) + 3 Dense layers (200, 100, 10 neurons)
4. **Very Complex Model**: 5 Conv2D layers (64, 64, 128, 128, 256 filters) + 4 Dense layers (512, 256, 128, 10 neurons)

## 📊 Key Findings

### Model Performance Comparison
- **Simple Model**: 98.408% accuracy
- **Baseline Model**: 99.008% accuracy
- **Complex Model**: 99.013% accuracy
- **Very Complex Model**: 99.152% accuracy (best performance)

### Learning Rate Impact
- **LR = 0.001**: 98.518% accuracy (too slow convergence)
- **LR = 0.01**: 98.992% accuracy (optimal)
- **LR = 0.1**: 10.033% accuracy (model fails to learn - overshooting)

### Epoch Analysis
- **10 Epochs**: 98.878% accuracy, overfitting gap: 0.980%
- **20 Epochs**: 99.140% accuracy, overfitting gap: 0.860% (train accuracy reaches 100%)

## 🚀 Features

- **5-Fold Cross Validation**: Robust evaluation using k-fold cross-validation
- **Automatic Overfitting Detection**: Calculates train/validation accuracy gaps
- **Comprehensive Experimentation**: Tests multiple hyperparameter combinations
- **Visualization**: Generates learning curves and performance plots
- **Results Export**: Saves all results in JSON format for analysis

## 📁 Project Structure

```
REZA_ODEV/
├── main.py                 # Main experiment script
├── requirement.txt         # Python dependencies
├── readme.md              # This file
├── experiment_results.json # All experimental results (generated)
└── results/
    └── plots/             # Generated visualization plots
        ├── *_curves.png   # Learning curves (loss & accuracy)
        └── *_boxplot.png  # Accuracy distribution plots
```

## 🔧 Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd REZA_ODEV
```

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirement.txt
```

## 💻 Usage

Run all experiments:
```bash
python main.py
```

The script will:
1. Load and preprocess the MNIST dataset
2. Test different model architectures
3. Evaluate various learning rates
4. Analyze epoch effects on overfitting
5. Generate visualization plots
6. Save results to `experiment_results.json`

## 📈 Results

All experimental results are automatically saved to:
- **JSON File**: `experiment_results.json` - Contains all numerical results
- **Plots**: `results/plots/` - Learning curves and boxplots for each experiment

### Example Output

```
EXPERIMENT 1: Testing Different Model Architectures
============================================================
Evaluating: Baseline Model (3 Conv, 2 Dense)
Learning Rate: 0.01, Epochs: 10
============================================================
Fold 1/5: Accuracy = 99.058%
Fold 2/5: Accuracy = 98.958%
...
Results Summary:
  Mean Accuracy: 99.008% (std: 0.071%)
  Train Accuracy: 99.876%
  Validation Accuracy: 99.008%
  Overfitting Gap: 0.868%
```

## 🔬 Methodology

- **Dataset**: MNIST (28x28 grayscale handwritten digits)
- **Evaluation**: 5-Fold Cross Validation
- **Optimizer**: SGD with momentum (0.9)
- **Batch Size**: 32
- **Metrics**: Accuracy, Loss, Overfitting Gap

## 📝 Key Insights

1. **More Layers ≠ Always Better**: Very complex models show only marginal improvement (0.144% over baseline)
2. **Learning Rate is Critical**: Too high (0.1) causes complete failure; too low (0.001) slows convergence
3. **Epoch Optimization**: 20 epochs improves accuracy but train accuracy reaches 100%, indicating overfitting threshold
4. **Overfitting Patterns**: More complex models don't necessarily overfit more at 10 epochs

## 🛠️ Technologies Used

- **Python 3.10**
- **TensorFlow 2.15.0** / **Keras 2.15.0**
- **NumPy** - Numerical computations
- **Matplotlib** - Visualization
- **Scikit-learn** - Cross-validation

## 📄 License

This project is for educational purposes.

## 👤 Author

[Your Name]

## 🙏 Acknowledgments

- MNIST dataset by Yann LeCun
- TensorFlow/Keras team for the deep learning framework

---

**Note**: This project was developed as part of a Deep Learning course assignment to investigate CNN hyperparameters and their effects on model performance.


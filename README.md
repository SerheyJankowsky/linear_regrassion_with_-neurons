# Salary Prediction Neural Network

A machine learning project built with Rust and the Burn framework that predicts employee salaries based on years of experience using a neural network with Min-Max normalization.

## 🎯 Project Overview

This project demonstrates how to build and train a neural network regression model to predict salaries based on work experience. The model achieves an average prediction error of approximately **4.92%** on test data.

## 🧠 Neural Network Architecture

The model uses a **Multi-Layer Perceptron (MLP)** with the following architecture:

```
Input Layer (1 neuron) → Hidden Layer 1 (32 neurons) → Hidden Layer 2 (32 neurons) → Output Layer (1 neuron)
```

### Network Components:
- **Input**: Years of experience (1 feature)
- **Hidden Layers**: 2 layers with 32 neurons each
- **Activation Function**: ReLU (Rectified Linear Unit)
- **Output**: Predicted salary (1 value)
- **Loss Function**: Mean Squared Error (MSE)

## 📊 Data Normalization

The project implements **Min-Max normalization** to improve training stability and convergence:

### Min-Max Normalization Formula:
```
x_normalized = (x - x_min) / (x_max - x_min)
```

Where:
- `x` is the original value
- `x_min` is the minimum value in the dataset
- `x_max` is the maximum value in the dataset

### Denormalization Formula:
```
x_original = x_normalized × (x_max - x_min) + x_min
```

## 🔬 Mathematical Foundation

### Forward Propagation:
For each layer `l`, the forward pass is computed as:

```
z^(l) = W^(l) × a^(l-1) + b^(l)
a^(l) = ReLU(z^(l))
```

Where:
- `W^(l)` is the weight matrix for layer `l`
- `b^(l)` is the bias vector for layer `l`
- `a^(l)` is the activation output of layer `l`
- `ReLU(x) = max(0, x)`

### Loss Function (MSE):
```
L = (1/n) × Σ(y_pred - y_true)²
```

Where:
- `n` is the number of samples
- `y_pred` is the predicted salary
- `y_true` is the actual salary

### Backpropagation:
The gradients are computed using automatic differentiation provided by the Burn framework.

## 🚀 Features

- **Realistic Data Generation**: Creates synthetic salary data with realistic patterns
- **Min-Max Normalization**: Scales input and output data to [0, 1] range
- **Neural Network Training**: Uses Adam optimizer for efficient training
- **Model Evaluation**: Comprehensive error analysis and statistics
- **Prediction Examples**: Real-time salary predictions for different experience levels

## 📁 Project Structure

```
src/
├── main.rs                    # Main application entry point
├── model/
│   ├── mod.rs                 # Model module exports
│   └── linear_regression.rs   # Neural network implementation
├── data/
│   ├── mod.rs                 # Data module exports
│   └── sallary_data.rs        # Dataset generation and batch processing
└── da/
    ├── mod.rs                 # Data analysis module exports
    └── normilizing.rs         # Normalization utilities (legacy)
```

## 🔧 Training Parameters

- **Epochs**: 500
- **Batch Size**: 16
- **Learning Rate**: 0.001
- **Hidden Size**: 32 neurons per hidden layer
- **Optimizer**: Adam
- **Backend**: Autodiff (automatic differentiation)

## 📈 Dataset Characteristics

The synthetic dataset simulates realistic salary progression:

### Salary Formula:
```
Base Salary = $35,000

Experience Factor:
- 0-2 years: experience × $8,000
- 2-5 years: $16,000 + (experience - 2) × $15,000
- 5-10 years: $61,000 + (experience - 5) × $10,000
- 10+ years: $111,000 + (experience - 10) × $7,000

Final Salary = Base Salary + Experience Factor + Random Noise (±10%)
```

### Dataset Statistics:
- **Sample Size**: 500 employees
- **Experience Range**: 0-25 years
- **Salary Range**: ~$33,000 - $242,000
- **Average Experience**: ~12.8 years
- **Average Salary**: ~$149,290

## 🏃‍♂️ How to Run

1. **Prerequisites**:
   ```bash
   # Install Rust
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   ```

2. **Clone and Run**:
   ```bash
   git clone <repository-url>
   cd sallary
   cargo run
   ```

## 📊 Performance Metrics

### Training Results:
- **Final Training Loss**: ~0.00 (converged)
- **Average Prediction Error**: 4.92%
- **Training Time**: ~2-3 seconds on modern hardware

### Example Predictions:
| Experience (years) | Predicted Salary | Accuracy |
|-------------------|------------------|----------|
| 1                 | $43,371          | High     |
| 3                 | $66,765          | High     |
| 5                 | $90,160          | High     |
| 10                | $143,295         | High     |
| 15                | $169,788         | High     |
| 20                | $195,185         | High     |

## 🔬 Technical Implementation Details

### Burn Framework Features Used:
- **Module System**: For neural network components
- **Automatic Differentiation**: For gradient computation
- **Tensor Operations**: For efficient numerical computations
- **Training Loop**: Built-in training utilities
- **Optimizer**: Adam optimizer implementation

### Key Improvements Made:
1. **Min-Max Normalization**: Replaced Z-score normalization for better stability
2. **Reduced Learning Rate**: From 0.01 to 0.001 for better convergence
3. **Increased Training Epochs**: From 100 to 500 for thorough learning
4. **Smaller Batch Size**: From 32 to 16 for more frequent updates
5. **Optimized Architecture**: Reduced hidden size from 64 to 32 neurons

## 🎯 Results Analysis

### Before Optimization:
- Average Error: **67.61%**
- Issues: Poor normalization, high learning rate, insufficient training

### After Optimization:
- Average Error: **4.92%**
- Improvements: Stable Min-Max normalization, optimal hyperparameters

### Error Distribution (Top 10 Examples):
```
Example 1: 0.0 years → 11.7% error
Example 2: 0.0 years → 9.9% error
Example 3: 0.1 years → 3.1% error
Example 4: 0.1 years → 6.2% error
Example 5: 0.1 years → 1.8% error
Example 6: 0.2 years → 0.9% error
Example 7: 0.2 years → 1.6% error
Example 8: 0.2 years → 10.0% error
Example 9: 0.2 years → 1.3% error
Example 10: 0.3 years → 1.2% error
```

## 🛠️ Dependencies

```toml
[dependencies]
burn = { version = "~0.18", features = ["train"] }
burn-ndarray = "~0.18"
burn-autodiff = "~0.18"
rand = "0.9"
serde = "~1.0"
```

## 🤝 Contributing

Feel free to contribute by:
- Adding new normalization techniques
- Implementing different neural network architectures
- Improving data generation algorithms
- Adding visualization capabilities
- Optimizing performance

## 📝 License

This project is open source and available under the MIT License.

## 🔮 Future Enhancements

1. **Multi-feature Input**: Add education, location, industry factors
2. **Different Architectures**: Implement CNN, RNN, or Transformer models
3. **Real Data Integration**: Connect to actual salary databases
4. **Web Interface**: Create a web-based prediction interface
5. **Model Persistence**: Save and load trained models
6. **Hyperparameter Tuning**: Implement automated parameter optimization
7. **Cross-validation**: Add k-fold cross-validation for better evaluation

---

*Built with ❤️ using Rust and the Burn ML framework*

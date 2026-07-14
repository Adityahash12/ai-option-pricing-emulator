# AI Option Pricing Emulator

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)
![Flask](https://img.shields.io/badge/Flask-Web_App-black.svg)

This repository contains a high-performance **Neural Network Emulator** that learns the Black-Scholes-Merton option pricing formula using PyTorch. 

By replacing complex closed-form mathematical evaluations with batched neural network matrix multiplications, this emulator achieves **32.0× faster inference** for European Call and Put options while maintaining **R² > 0.9998** accuracy.

## 🚀 Features

- **Blazing Fast**: Achieves ~1.37 μs per option call via batched inference, compared to ~43.89 μs for traditional mathematical loops.
- **High Accuracy**: Mean Absolute Error (MAE) of ~$0.30 across a pricing spectrum of $0–$157.
- **Dual Outputs**: A single Multi-Layer Perceptron (MLP) architecture simultaneously prices both Call and Put options.
- **Interactive Dashboard**: Includes a premium, dark-themed Flask web dashboard for real-time inference and Greeks calculation.

## 📈 Performance Metrics

| Metric | Target | Achieved |
|--------|--------|----------|
| R² (Call) | > 0.999 | **0.99986** | 
| R² (Put) | > 0.999 | **0.99982** |
| MAE (Call) | — | **$0.30** | 
| MAE (Put) | — | **$0.28** |
| Speedup | > 5× | **32.0×** |

*Note: For a deep dive into edge-cases, feature importance, and our solution to the near-zero MAPE inflation issue, please see [REPORT.md](./REPORT.md).*

---

## 💻 Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Adityahash12/ai-option-pricing-emulator.git
   cd ai-option-pricing-emulator
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Interactive Dashboard:**
   ```bash
   python3 app.py
   ```
   *Then open your browser to `http://127.0.0.1:5050`*

## 🧠 Training the Model from Scratch

If you'd like to regenerate the synthetic dataset and train the model from scratch:

1. **Generate the synthetic dataset (100,000 samples):**
   ```bash
   python3 dataset.py
   ```
2. **Train the PyTorch Model:**
   ```bash
   python3 train_model.py
   ```
3. **Evaluate and Benchmark the Model:**
   ```bash
   python3 evaluate.py
   ```
4. **Generate the Visualizations:**
   ```bash
   python3 visualize.py
   ```

## 🏗️ Architecture

The model is built using PyTorch and utilizes engineered features (**Moneyness** and **Log-Moneyness**) to drastically speed up convergence. 

**Structure:**
`Input(7) → Linear(512) → BatchNorm → ReLU → Dropout(0.1) → Linear(256) → BatchNorm → ReLU → Dropout(0.1) → Linear(128) → BatchNorm → ReLU → Dropout(0.05) → Linear(64) → BatchNorm → ReLU → Linear(2) → Clamp(min=0)`

Trained using `MSELoss` and a `CosineAnnealingWarmRestarts` learning rate scheduler.

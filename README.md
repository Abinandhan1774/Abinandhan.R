# Transformer Architecture Using PyTorch

## Project Overview

This project implements a beginner-friendly Transformer architecture using Python and PyTorch.

It demonstrates the fundamental components of the Transformer model, including embeddings, positional encoding, attention mechanisms, encoder-decoder architecture, model training, and prediction.

## Features

- Token Embedding
- Positional Encoding
- Self-Attention
- Multi-Head Attention
- Feed Forward Network
- Transformer Encoder
- Transformer Decoder
- Model Training (100 epochs)
- Model Saving and Loading
- Prediction
- Model Parameter Verification

## Technologies

- Python
- PyTorch
- NumPy
- Matplotlib

## Project Structure

```text
Transformer_Architecture/
│
├── model/
│   └── transformer.py
│
├── outputs/
│   └── transformer_model.pth
│
├── main.py
├── predict.py
├── test_model.py
├── verify_model.py
├── requirements.txt
└── README.md
```

## Installation

### 1. Open the project folder

```powershell
cd E:\GenAI-Projects\Transformer_Architecture
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## How to Run

### 1. Train the Transformer model

```powershell
.\.venv\Scripts\python.exe main.py
```

This trains the model for 100 epochs and saves the trained weights in the `outputs` folder.

### 2. Test the model

```powershell
.\.venv\Scripts\python.exe test_model.py
```

### 3. Generate predictions

```powershell
.\.venv\Scripts\python.exe predict.py
```

### 4. Verify model parameters

```powershell
.\.venv\Scripts\python.exe verify_model.py
```

## Learning Objectives

- Understand Transformer architecture.
- Learn how attention mechanisms work.
- Understand encoder and decoder components.
- Practice model training using PyTorch.
- Learn how to save, load, and test trained models.

## Project Note

This is an educational implementation using a simple demonstration task. It is designed for learning fundamental Transformer concepts and is not a production-ready Large Language Model.

## Author

Abhinandhan

GitHub: https://github.com/Abinandhan1774

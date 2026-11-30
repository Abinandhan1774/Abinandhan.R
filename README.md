
# Transformer Architecture Using PyTorch

## Project Overview
A beginner-friendly implementation of Transformer architecture using Python and PyTorch.

## Features
- Token Embedding
- Positional Encoding
- Self Attention
- Multi-Head Attention
- Feed Forward Network
- Transformer Encoder
- Transformer Decoder
- Model Saving and Loading
- Prediction output from `test_model.py`

## Technologies
- Python
- PyTorch
- NumPy
- Matplotlib

## How to Run

### 1. Install dependencies

```powershell
cd C:\Users\DELL\Documents\Transformer_Architecture
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

VS Code is configured to use `venv\Scripts\python.exe` automatically.
Run the scripts with the project virtual environment rather than the system
Python interpreter:

### 2. Initialize and save the model

```powershell
.\venv\Scripts\python.exe main.py
```

### 3. Test the model

```powershell
.\venv\Scripts\python.exe test_model.py
```

## Project Structure

```text
model/         - Transformer components
data/          - Project data
outputs/       - Saved model
main.py        - Initializes and saves the demonstration model
test_model.py  - Loads and tests the model
```

## Learning Objective
Understand the fundamental architecture of Transformers and how attention mechanisms process token sequences.

## Note
This is an educational Transformer implementation using a simple copy-task setup. It is not a production-ready language model. `main.py` currently saves an initialized model; it does not train the model yet.

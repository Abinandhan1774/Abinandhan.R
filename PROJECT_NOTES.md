
# Transformer Architecture Project

## 1. Project Overview
This project implements a simple Transformer architecture using Python and PyTorch.

## 2. Technologies Used
- Python
- PyTorch
- NumPy
- VS Code

## 3. Project Components

### Embedding
Converts input token IDs into numerical vectors.

### Positional Encoding
Adds information about token positions.

### Self Attention
Helps the model understand relationships between tokens.

### Multi-Head Attention
Uses multiple attention heads to learn different relationships.

### Feed Forward Network
Processes the attention output.

### Transformer Encoder
Processes the input sequence.

### Transformer Decoder
Uses the encoder output and previous target tokens.

### Transformer Model
Combines the encoder and decoder.

## 4. Training
The model is trained using a simple copy task.

It learns to reproduce the input token sequence.

## 5. Model Saving
The trained model is saved in:

outputs/transformer_model.pth

## 6. Testing
Run:

python test_model.py

## 7. Prediction
Run:

python predict.py

## 8. Project Status
- Transformer components created
- Model training completed
- Model saved
- Model loading tested
- Prediction program created

## 9. Learning Outcome
Learned the basic architecture and working principles of a Transformer using PyTorch.

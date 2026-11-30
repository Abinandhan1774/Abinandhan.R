
# Transformer Architecture - Project Report

## 1. Introduction
This project demonstrates a basic Transformer architecture implemented using Python and PyTorch.

## 2. Objective
To understand how Transformer models process sequential data using attention mechanisms.

## 3. Technologies
- Python
- PyTorch
- NumPy
- Matplotlib

## 4. Architecture
The project contains:

1. Token Embedding
2. Positional Encoding
3. Self Attention
4. Multi-Head Attention
5. Feed Forward Network
6. Transformer Encoder
7. Transformer Decoder
8. Transformer Model

## 5. Model Training
The model was trained on a simple sequence-copying task.

Training configuration:
- Vocabulary size: 10
- Embedding dimension: 32
- Attention heads: 4
- Hidden dimension: 64
- Epochs: 300
- Learning rate: 0.001

## 6. Model Testing
The trained model was saved and loaded successfully.

Test input:
[3, 5, 4, 6]

The model was tested using test_model.py.

## 7. Prediction
A separate prediction program was created using predict.py.

## 8. Attention Visualization
An attention heatmap was generated using Matplotlib.

Image location:
outputs/attention_heatmap.png

## 9. Conclusion
This project helped demonstrate the basic building blocks of Transformer architecture, including self-attention, encoder-decoder processing, training, saving, loading, and visualization.

Note:
This is an educational implementation, not a production language model.

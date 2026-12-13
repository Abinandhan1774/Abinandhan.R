# AI Employee Policy Chatbot

## Project Overview

The AI Employee Policy Chatbot is a Generative AI application designed to answer employee questions using company policy documents.

It uses Retrieval-Augmented Generation (RAG) concepts to process policy documents, create text embeddings, and retrieve relevant information based on user questions.

This project currently uses a sample employee leave policy for learning and demonstration purposes.

## Features

- Employee leave policy question answering.
- PDF document processing.
- Text extraction and document chunking.
- Text embeddings using Sentence Transformers.
- Semantic similarity search.
- Retrieval of relevant policy information.
- Beginner-friendly RAG implementation.

## Technologies Used

- Python
- PyTorch
- LangChain Text Splitters
- Sentence Transformers
- NumPy
- PyPDF
- RAG Architecture

## Sample Policy Information

The sample training document contains:

- Casual Leave: 12 days per year.
- Sick Leave: 10 days per year.
- Annual Leave: 15 days per year.
- Planned leave requests require advance notice.
- Leave requests require manager approval.

*Note: These are fictional sample policies, not real company rules.*

## Project Structure

```text
AI-Powered Employee Policy Chatbot/
│
├── Leave_Policy.pdf
├── build_policy_data.py
├── create_embeddings.py
├── .venv/
└── README.md
```

## Installation

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
pip install torch numpy pypdf sentence-transformers langchain-text-splitters
```

## Run the Project

Build the policy data:

```powershell
python build_policy_data.py
```

Create embeddings:

```powershell
python create_embeddings.py
```

Follow the project scripts to process policy documents and retrieve relevant information.

## Example Question

**Question:** How many casual leave days are allowed?

**Expected Answer:** Employees are eligible for 12 casual leave days per year.

## What I Learned

- Understanding RAG architecture.
- Extracting text from PDF documents.
- Splitting documents into chunks.
- Generating text embeddings.
- Semantic similarity search.
- Building document-based GenAI applications.

## Future Improvements

- Add more employee policy documents.
- Build an interactive Streamlit interface.
- Integrate a Large Language Model (LLM).
- Improve answer generation and source citations.
- Add support for multiple PDF documents.

## Author

**Abhinandhan**

GitHub: https://github.com/Abinandandhan1774
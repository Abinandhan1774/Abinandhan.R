# LangChain RAG Chatbot

## Project Overview

This project demonstrates a beginner-friendly Retrieval-Augmented Generation (RAG) chatbot built using Python and LangChain.

The chatbot loads information from a PDF document, splits the content into smaller chunks, and prepares it for retrieval so users can ask questions based on the document.

## Features

- Load PDF documents.
- Extract text from PDF files.
- Split documents into smaller chunks.
- Prepare documents for semantic search.
- Retrieve relevant information based on user questions.
- Understand the basic RAG workflow.

## Technologies Used

- Python
- LangChain
- PyPDF
- Sentence Transformers
- Vector Search
- RAG Architecture

## Project Structure

```text
LANGCHAIN_RAG_CHATBOT/
│
├── documents/
│   ├── load_document.py
│   └── sample.pdf
│
├── load_document.py
├── README.md
└── requirements.txt
```

*Note: The folder structure may vary depending on the project version.*

## Installation

Clone the repository:

```bash
git clone https://github.com/Abinandhan1774/Abinandhan.R.git
```

Open the project folder:

```bash
cd Abinandhan.R/LANGCHAIN_RAG_CHATBOT
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python load_document.py
```

## What I Learned

- Understanding Retrieval-Augmented Generation (RAG).
- Loading and processing PDF documents.
- Text splitting and chunking.
- Working with LangChain.
- Preparing documents for retrieval-based question answering.

## Project Purpose

This is an educational GenAI project developed to understand the fundamentals of document-based AI applications.

## Author

**Abhinandhan**

GitHub: https://github.com/Abinandhan1774
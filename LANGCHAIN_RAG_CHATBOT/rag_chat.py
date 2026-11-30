import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


PROJECT_ROOT = Path(__file__).resolve().parent
PDF_PATH = PROJECT_ROOT / "documents" / "sample.pdf"
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "if",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "who",
    "why",
    "with",
    "you",
    "your",
    "about",
    "pdf",
}


def load_and_split() -> list[Document]:
    if not PDF_PATH.is_file():
        raise FileNotFoundError(f"PDF file not found: {PDF_PATH}")

    documents = PyPDFLoader(str(PDF_PATH)).load()
    if not documents:
        raise ValueError(f"No pages were loaded from the PDF: {PDF_PATH}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError(f"No text chunks were created from the PDF: {PDF_PATH}")

    return chunks


def _normalize_text(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [token for token in cleaned.split() if token and token not in STOP_WORDS]


def _find_local_matches(question: str, chunks: list[Document], limit: int = 3) -> list[Document]:
    query_terms = set(_normalize_text(question))
    if not query_terms:
        return chunks[:limit]

    scored = []
    for chunk in chunks:
        terms = _normalize_text(chunk.page_content)
        score = sum(1 for term in query_terms if term in terms)
        if score > 0:
            scored.append((score, chunk))

    if not scored:
        return chunks[:limit]

    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored[:limit]]


def _generate_local_answer(question: str, chunks: list[Document]) -> str:
    matches = _find_local_matches(question, chunks)
    if not matches:
        return "I could not find a matching answer in the PDF."

    context = "\n\n".join(
        f"[Page {doc.metadata.get('page', 0) + 1}]\n{doc.page_content.strip()}"
        for doc in matches
    )

    first = matches[0].page_content.strip().replace("\n", " ")
    first = re.sub(r"\s+", " ", first)

    answer_prefix = "Based on the PDF, "
    if "what" in question.lower() and "pdf" in question.lower():
        return f"{answer_prefix}{first[:400]}"
    if "about" in question.lower() or "summary" in question.lower():
        return f"{answer_prefix}{first[:400]}"
    return f"{answer_prefix}the most relevant information is: \n\n{context}"


def main() -> None:
    env_path = PROJECT_ROOT / ".env"
    load_dotenv(env_path, override=True)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raw_env = env_path.read_text(encoding="utf-8").strip() if env_path.exists() else ""
        if raw_env and "=" not in raw_env:
            api_key = raw_env.strip().strip('"\'')
            os.environ["OPENAI_API_KEY"] = api_key

    chunks = load_and_split()
    print("Ready. Ask a question, or type 'exit' to quit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        if not api_key:
            print("\nAssistant: " + _generate_local_answer(question, chunks))
            continue

        try:
            from langchain_community.vectorstores import FAISS
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings

            vector_store = FAISS.from_documents(chunks, OpenAIEmbeddings(model="text-embedding-3-small"))
            matches = vector_store.similarity_search(question, k=4)
            context = "\n\n".join(
                f"[Page {document.metadata.get('page', 0) + 1}]\n{document.page_content}"
                for document in matches
            )
            chat_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Answer using only the supplied PDF excerpts. "
                        "If they do not contain the answer, say you could not find it in the PDF. "
                        "Cite relevant page numbers in your answer.",
                    ),
                    ("human", "Question: {question}\n\nPDF excerpts:\n{context}"),
                ]
            )
            answer = chat_model.invoke(prompt.format_messages(question=question, context=context))
            print(f"\nAssistant: {answer.content}")
        except Exception as exc:  # fall back to local question-answering if OpenAI key is unavailable or quota is exhausted
            status_code = getattr(exc, "status_code", None)
            message = str(exc).lower()
            if status_code == 429 or "credits remaining" in message or "rate limit" in message or "api key" in message:
                print("\nAssistant: " + _generate_local_answer(question, chunks))
            else:
                print(f"\nAssistant: I hit a retrieval error: {exc}\nUsing the offline PDF answer fallback instead.")
                print("\nAssistant: " + _generate_local_answer(question, chunks))


if __name__ == "__main__":
    main()

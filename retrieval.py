import json
import os
import re
from collections import deque
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama


load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
CHROMA_FOLDER = os.getenv("CHROMA_FOLDER", "db/chroma")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
FMP_FOLDER = os.getenv("FMP_FOLDER", "data/fmp")

# Number of past question/answer pairs kept for follow-up questions.
MAX_HISTORY_TURNS = 6

llm = ChatOllama(
    model=OLLAMA_MODEL,
    temperature=0.2,
    num_ctx=8192   # default is small; financial records are long and get cut off
)

# --------------------------------------------------
# Conversation memory (simple, bounded, no deprecated classes)
# --------------------------------------------------

history = deque(maxlen=MAX_HISTORY_TURNS)


def get_chat_history():
    """Return previous conversation as plain text."""

    return "\n".join(
        f"User: {question}\nAssistant: {answer}"
        for question, answer in history
    )


# --------------------------------------------------
# Company detection
# --------------------------------------------------

STOP_WORDS = {"the", "a", "an", "of", "and", "group", "holdings", "global"}


def build_company_aliases(fmp_folder=FMP_FOLDER):
    """
    Build a lookup like {"apple": "AAPL", "apple inc.": "AAPL", "aapl": "AAPL"}
    from every data/fmp/<TICKER>/profile.json file.
    """

    aliases = {}

    for profile in Path(fmp_folder).glob("*/profile.json"):

        ticker = profile.parent.name
        aliases[ticker.lower()] = ticker

        try:
            data = json.loads(profile.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue

        record = data[0] if isinstance(data, list) and data else data

        if not isinstance(record, dict):
            continue

        name = record.get("companyName", "")

        if name:
            aliases[name.lower()] = ticker

            first_word = name.split()[0].lower().strip(".,")

            if first_word not in STOP_WORDS:
                aliases[first_word] = ticker   # "apple" -> AAPL

    return aliases


ALIASES = build_company_aliases()

# Manual aliases for names that don't match the profile's company name
ALIASES["alphatech"] = "ALPH"    # uploaded file, no profile.json
ALIASES["google"] = "GOOGL"      # profile says "Alphabet Inc."


def detect_company(question):
    """
    Return the ticker mentioned in the question, or None.
    Matches possessives and plurals too ("google's", "googles").
    """

    q = question.lower()

    # Longest aliases first so "apple inc." wins over "apple".
    for alias in sorted(ALIASES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(alias)}(?:'s|s)?\b", q):
            return ALIASES[alias]

    return None


YEAR_PATTERN = re.compile(r"\b((?:19|20)\d{2})\b")


def detect_year(question):
    """Return a year like "2024" if the question mentions one, else None."""

    match = YEAR_PATTERN.search(question)
    return match.group(1) if match else None


# --------------------------------------------------
# Load vectorstore from ChromaDB (loaded once, reused)
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_vectorstore():
    """
    Load the existing Chroma vector database.
    The embedding model is loaded only once.
    """

    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={
            "normalize_embeddings": True
        }
    )

    vectorstore = Chroma(
        persist_directory=str(CHROMA_FOLDER),
        embedding_function=embedding_model
    )

    return vectorstore


# --------------------------------------------------
# Retrieve chunks from ChromaDB
# --------------------------------------------------

def retrieve_chunks(query, k=5, company=None, year=None):
    """
    Retrieve the most relevant chunks for a user query.

    Args:
        query: Search text.
        k: Number of chunks to retrieve.
        company: Ticker to restrict the search to (optional).
        year: Fiscal year such as "2024" to restrict the search to (optional).

    Returns:
        List of relevant LangChain Document objects.
    """

    vectorstore = load_vectorstore()

    conditions = []

    if company:
        conditions.append({"company": company})

    if year:
        conditions.append({"fiscal_year": year})

    if not conditions:
        search_filter = None
    elif len(conditions) == 1:
        search_filter = conditions[0]
    else:
        search_filter = {"$and": conditions}

    return vectorstore.similarity_search(
        query=query,
        k=k,
        filter=search_filter
    )


def build_context(chunks):
    """
    Combine retrieved chunks into one context string.
    No chunk labels, so the model never mentions them.
    """

    return "\n\n---\n\n".join(chunk.page_content for chunk in chunks)


# --------------------------------------------------
# Generate answer using Ollama
# --------------------------------------------------

def generate_answer(question, context, company=None, year=None):
    """
    Generate an answer using retrieved financial context
    and previous conversation history.
    """

    chat_history = get_chat_history()

    scope = "all companies in the context"
    if company:
        scope = f"company {company}"
        if year:
            scope += f", fiscal year {year}"

    prompt = f"""
You are an expert Financial Analysis Assistant.

Use ONLY the retrieved financial context for financial facts.

Use the previous conversation to understand follow-up references such as:
- it
- its
- that company
- previous company
- previous value
- a bare year or period such as "for 2025"

Rules:
1. Never use outside knowledge.
2. Never guess missing values.
3. Do not compare values unless the user explicitly asks.
4. Do not compare different periods unless the user asks.
5. Never mention chunks, metadata, retrieval, or internal documents.
6. If the requested information is unavailable, say:
   "The requested information is not available in the provided documents."
7. Answer only about the company named in the question. Ignore context about other companies.
8. State the period for every figure.
9. If the context contains the requested figure for the requested company
   and period, state it. Only say it is unavailable if it is truly missing.

Previous conversation:
{chat_history}

Retrieved financial context:
{context}

Question scope: {scope}

Current question:
{question}

Answer:
"""

    try:
        response = llm.invoke(prompt)
        answer = response.content

        history.append((question, answer))

        return answer

    except Exception as error:
        return (
            "Could not connect to Ollama. Start the Ollama application "
            "or run 'ollama serve', then try again.\n"
            f"Technical error: {error}"
        )


# --------------------------------------------------
# Turn a follow-up into a standalone question
# --------------------------------------------------

def rewrite_follow_up(question, last_question):
    """
    Rewrite a short follow-up ("what was it for 2025") into a complete
    question using the previous question. Falls back to the original
    wording if the rewrite looks wrong.
    """

    prompt = f"""Rewrite the follow-up question so it can be understood on its own.
Keep the company and topic from the previous question unless the follow-up
changes them. Output ONLY the rewritten question, nothing else.

Previous question: {last_question}
Follow-up question: {question}

Rewritten question:"""

    try:
        rewritten = llm.invoke(prompt).content.strip().strip('"').strip()
    except Exception:
        return f"{last_question} {question}"

    # Guard against empty or rambling output from a small model.
    if not rewritten or len(rewritten) > 300 or "\n" in rewritten:
        return f"{last_question} {question}"

    return rewritten


# --------------------------------------------------
# Ask questions
# --------------------------------------------------

def ask():
    """
    Run the financial question-answer loop with conversation memory.
    """

    last_company = None
    last_year = None
    last_question = None

    while True:

        question = input(
            "\nAsk a financial question "
            "(type 'back' for menu, 'clear' to clear memory, "
            "or 'exit' to close): "
        ).strip()

        if not question:
            print("\nPlease enter a question.")
            continue

        command = question.lower()

        if command == "back":
            return "menu"

        if command == "exit":
            print("\nThank you for using the Finance Analyzer!")
            return "exit"

        if command == "clear":
            history.clear()
            last_company = None
            last_year = None
            last_question = None
            print("\nConversation memory cleared.")
            continue

        debug = False

        if command.startswith("debug "):
            debug = True
            question = question[6:].strip()

            if not question:
                print("\nEnter a question after 'debug'.")
                continue

        detected = detect_company(question)
        year = detect_year(question)

        if detected:
            # A new question about a company: use it as written.
            company = detected
            year_used = year
            standalone = question
        else:
            # A follow-up ("what was it for 2025", "its net income"):
            # borrow company and year, and make the question complete.
            company = last_company
            year_used = year or last_year

            if last_question:
                standalone = rewrite_follow_up(question, last_question)
            else:
                standalone = question

            if year_used and year_used not in standalone:
                standalone += f" (fiscal year {year_used})"

        last_company = company
        last_year = year_used
        last_question = standalone

        if debug:
            print(f"\nCompany filter    : {company}")
            print(f"Year filter       : {year_used}")
            print(f"Standalone question: {standalone}")

        chunks = retrieve_chunks(
            standalone,
            k=6 if year_used else 5,
            company=company,
            year=year_used
        )

        if not chunks:
            if year_used:
                print("\nThe requested information is not available "
                      "in the provided documents.")
            else:
                print("\nNo relevant financial information found.")
            continue

        if debug:

            print("\nRetrieved Chunks")
            print("-" * 60)

            for index, chunk in enumerate(chunks, start=1):

                print(f"\nChunk {index}")
                print("Metadata:", chunk.metadata)
                print(chunk.page_content)

        context = build_context(chunks)

        answer = generate_answer(
            question=standalone,
            context=context,
            company=company,
            year=year_used
        )

        print("\nAnswer")
        print("-" * 60)
        print(answer)
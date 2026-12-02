import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# --------------------------------------------------
# Settings
# --------------------------------------------------

DATA_FOLDER = Path(os.getenv("DATA_FOLDER", "data"))
FMP_FOLDER = Path(os.getenv("FMP_FOLDER", "data/fmp"))
REPORTS_FOLDER = Path(os.getenv("REPORTS_FOLDER", "data/reports"))
UPLOAD_FOLDER = Path(os.getenv("UPLOAD_FOLDER", "data/uploads"))
CHROMA_FOLDER = Path(os.getenv("CHROMA_FOLDER", "db/chroma"))

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

# One record (one company, one year) is kept as ONE document so that the
# company and year always stay together. Only documents longer than this
# are split (for example a very long company description).
MAX_DOC_CHARS = int(os.getenv("MAX_DOC_CHARS", "4000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

SUPPORTED_EXTENSIONS = {".json", ".pdf", ".csv", ".xlsx", ".xls", ".txt"}


# --------------------------------------------------
# Upload helper
# --------------------------------------------------

def save_uploaded_file(file_path):
    """
    Validate and copy a user file into the uploads directory.
    """

    source_path = Path(file_path)

    if not source_path.exists():
        raise FileNotFoundError(f"File does not exist: {source_path}")

    if not source_path.is_file():
        raise ValueError(f"The supplied path is not a file: {source_path}")

    extension = source_path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {extension}. "
            "Supported types are JSON, CSV, PDF, Text, Excel and XLSX."
        )

    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

    destination_path = UPLOAD_FOLDER / source_path.name

    # Copying a file onto itself raises an error, so skip it.
    if source_path.resolve() != destination_path.resolve():
        shutil.copy2(source_path, destination_path)

    return destination_path


# --------------------------------------------------
# Find and load JSON files
# --------------------------------------------------

def find_data_files(data_folder=DATA_FOLDER):
    """
    Find all supported files inside the data folder.
    """

    data_folder = Path(data_folder)

    if not data_folder.exists():
        print(f"Error: Folder '{data_folder}' does not exist.")
        return []

    files = [
        path
        for path in data_folder.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    return sorted(files)


def load_json_file(file_path):
    """
    Load and return data from one JSON file, or None on failure.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        print(f"Error: File '{file_path}' does not exist.")
        return None

    if file_path.suffix.lower() != ".json":
        print(f"Error: '{file_path}' is not a JSON file.")
        return None

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)

    except json.JSONDecodeError:
        print(f"Error: '{file_path}' contains invalid JSON.")
        return None

    except Exception as error:
        print(f"Error while reading '{file_path}': {error}")
        return None


# --------------------------------------------------
# JSON -> readable text
# --------------------------------------------------

def make_readable_key(key):
    """
    marketCap -> Market Cap, full_time_employees -> Full Time Employees
    """

    key = str(key).replace("_", " ")
    key = re.sub(r"(?<!^)(?=[A-Z])", " ", key)

    return key.title()


def json_to_text(json_data):
    """
    Convert a dict (or a list of dicts) into readable "Key : value" lines.
    Empty values (None, "") are skipped so they don't add noise.
    """

    if isinstance(json_data, list):
        parts = [
            json_to_text(record)
            for record in json_data
            if isinstance(record, dict)
        ]
        return "\n\n".join(part for part in parts if part)

    if not isinstance(json_data, dict):
        return ""

    lines = []

    for key, value in json_data.items():

        if value is None or value == "":
            continue

        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)

        lines.append(f"{make_readable_key(key)} : {value}")

    return "\n".join(lines)


# --------------------------------------------------
# Record helpers
# --------------------------------------------------

def get_field(record, *names):
    """Case-insensitive field lookup. Returns the first non-empty match."""

    lowered = {str(k).lower(): v for k, v in record.items()}

    for name in names:
        value = lowered.get(name.lower())
        if value not in (None, ""):
            return value

    return None


def record_year(record):
    """
    Work out the year of a record as a string like "2024", or "".
    Uses fiscalYear, then date, then period (if it looks like a date).
    """

    for name in ("fiscalYear", "fiscal_year", "date", "period"):
        value = get_field(record, name)
        if value is not None:
            match = re.match(r"(\d{4})", str(value))
            if match:
                return match.group(1)

    return ""


def clean_metadata(metadata):
    """Chroma only accepts str / int / float / bool values."""

    return {
        key: ("" if value is None else value)
        for key, value in metadata.items()
    }


def records_to_documents(
    records,
    file_path,
    company,
    company_name="",
    document_type="",
    uploaded=False,
):
    """
    Turn a list of records into LangChain Documents: one per record.
    Every document starts with the company, type and year, and the same
    values are stored in metadata so retrieval can filter on them.
    """

    file_path = Path(file_path)
    label = document_type.replace("_", " ").title()
    documents = []

    for index, record in enumerate(records, start=1):

        if not isinstance(record, dict):
            continue

        body = json_to_text(record)

        if not body:
            continue

        year = record_year(record)
        name = get_field(record, "company", "companyName") or company_name

        header = f"Company : {company}"
        if name and name != company:
            header += f" ({name})"
        header += f"\nDocument Type : {label}"
        if year:
            header += f"\nFiscal Year : {year}"

        documents.append(
            Document(
                page_content=f"{header}\n{body}",
                metadata=clean_metadata({
                    "company": company,
                    "company_name": name or "",
                    "document_type": document_type,
                    "fiscal_year": year,
                    "date": str(get_field(record, "date") or ""),
                    "period": str(get_field(record, "period") or ""),
                    "source": str(file_path),
                    "file_name": file_path.name,
                    "uploaded": uploaded,
                    "record_number": index,
                }),
            )
        )

    return documents


# --------------------------------------------------
# Load all JSON files in data/
# --------------------------------------------------

def load_company_names(fmp_folder=FMP_FOLDER):
    """Map ticker -> company name from each data/fmp/<TICKER>/profile.json."""

    names = {}

    for profile in Path(fmp_folder).glob("*/profile.json"):

        data = load_json_file(profile)

        if isinstance(data, list) and data:
            data = data[0]

        if isinstance(data, dict):
            names[profile.parent.name] = data.get("companyName", "")

    return names


def is_inside(path, folder):
    """True if path is inside folder."""

    try:
        return Path(path).resolve().is_relative_to(Path(folder).resolve())
    except OSError:
        return False


def load_json_documents(data_folder=DATA_FOLDER):
    """
    Load every JSON file under the data folder into Documents.
    """

    documents = []
    names = load_company_names()

    for file_path in find_data_files(data_folder):

        if file_path.suffix.lower() != ".json":
            continue

        data = load_json_file(file_path)

        if data is None:
            continue

        records = data if isinstance(data, list) else [data]
        records = [r for r in records if isinstance(r, dict)]

        if not records:
            continue

        if is_inside(file_path, FMP_FOLDER):
            company = file_path.parent.name                 # e.g. GOOGL
            uploaded = False
        else:
            first = records[0]
            company = (
                get_field(first, "ticker", "symbol")
                or file_path.stem.replace("_data", "").replace("_", " ").strip()
            )
            uploaded = True

        documents.extend(
            records_to_documents(
                records,
                file_path=file_path,
                company=str(company),
                company_name=names.get(str(company), ""),
                document_type=file_path.stem,
                uploaded=uploaded,
            )
        )

    return documents


def load_uploaded_json(file_path):
    """
    Load one uploaded JSON file into Documents (one per record).
    """

    file_path = Path(file_path)
    data = load_json_file(file_path)

    if data is None:
        raise ValueError(f"Could not read JSON file: {file_path}")

    if isinstance(data, dict):
        records = [data]
    elif isinstance(data, list):
        records = data
    else:
        raise ValueError("The JSON file must contain a dictionary or a list.")

    records = [r for r in records if isinstance(r, dict)]

    if not records:
        raise ValueError("The JSON file contains no records.")

    first = records[0]

    company = (
        get_field(first, "ticker", "symbol")
        or file_path.stem.replace("_data", "").replace("_", " ").strip()
    )

    return records_to_documents(
        records,
        file_path=file_path,
        company=str(company),
        document_type=file_path.stem,
        uploaded=True,
    )


# --------------------------------------------------
# Split, embed, store
# --------------------------------------------------

def split_documents(
    documents,
    chunk_size=MAX_DOC_CHARS,
    chunk_overlap=CHUNK_OVERLAP,
):
    """
    Split only the documents that are longer than chunk_size.
    Short records stay whole, so company and year are never separated
    from the numbers.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = []

    for document in documents:
        if len(document.page_content) <= chunk_size:
            chunks.append(document)
        else:
            chunks.extend(splitter.split_documents([document]))

    return chunks


def make_ids(chunks):
    """
    Stable IDs, so loading the same file twice updates the existing
    entries instead of creating duplicates.
    """

    ids = []
    seen = {}

    for chunk in chunks:

        meta = chunk.metadata
        base = f"{meta.get('source')}|{meta.get('record_number')}"
        count = seen.get(base, 0)
        seen[base] = count + 1

        ids.append(
            hashlib.sha256(f"{base}|{count}".encode()).hexdigest()
        )

    return ids


def create_embedding_model():
    """
    Create and return the HuggingFace embedding model.
    """

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_database():
    """
    Build and persist the Chroma vector database from everything in data/.
    Delete db/chroma first if you changed how documents are built.
    """

    from langchain_chroma import Chroma

    print("Loading JSON documents...")
    documents = load_json_documents()
    print(f"Documents loaded: {len(documents)}")

    print("\nSplitting documents...")
    chunks = split_documents(documents)
    print(f"Chunks created: {len(chunks)}")

    print("\nLoading embedding model...")
    embedding_model = create_embedding_model()

    print("\nCreating Chroma database...")

    CHROMA_FOLDER.mkdir(parents=True, exist_ok=True)

    vectorstore = Chroma(
        persist_directory=str(CHROMA_FOLDER),
        embedding_function=embedding_model,
    )

    vectorstore.add_documents(chunks, ids=make_ids(chunks))

    print("\nVector database created successfully!")
    print(f"Total entries in DB: {vectorstore._collection.count()}")

    return vectorstore


def add_uploaded_file_to_database(file_path):
    """
    Process an uploaded JSON file and add it to the existing ChromaDB.
    Returns (documents_created, chunks_created).
    """

    from langchain_chroma import Chroma

    file_path = Path(file_path)

    if file_path.suffix.lower() != ".json":
        raise ValueError(
            "Currently, database ingestion supports JSON files only."
        )

    documents = load_uploaded_json(file_path)
    chunks = split_documents(documents)

    vectorstore = Chroma(
        persist_directory=str(CHROMA_FOLDER),
        embedding_function=create_embedding_model(),
    )

    vectorstore.add_documents(chunks, ids=make_ids(chunks))

    print("Total entries in DB:", vectorstore._collection.count())

    return len(documents), len(chunks)
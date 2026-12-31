from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50)


from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    CSVLoader,
)

LOADERS = {
    ".txt": TextLoader,
    ".md": TextLoader,
    ".pdf": PyPDFLoader,
    ".csv": CSVLoader,
    ".docx": Docx2txtLoader,
}

DOCS_DIR = Path("data/docs")


def document_loader(path: Path):

    if not path.exists():
        raise FileNotFoundError(f"The file {path} does not exist.")

    sfx = path.suffix.lower()

    loader_class = LOADERS.get(path.suffix.lower())

    if loader_class is None:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    if loader_class == TextLoader:
        loader = TextLoader(
            str(path),
            encoding="utf-8",
            autodetect_encoding=True,
        )
    else:
        loader = loader_class(str(path))

    return loader.load()


def import_docs(directory: Path = DOCS_DIR):

    documents = []

    for file_path in directory.rglob("*"):

        if not file_path.is_file() or file_path.suffix.lower() not in LOADERS:
            continue

        try:
            docs = document_loader(file_path)

            for doc in docs:
                doc.metadata["source"] = str(file_path.relative_to(directory))

            documents.extend(docs)

            print(f"Loaded: {file_path.name}")

        except Exception as e:
            print(f"Failed to load {file_path.name}: : {type(e).__name__}: {e}")

    return documents


def load_chunks():
    docs = import_docs(DOCS_DIR)

    chunks = text_splitter.split_documents(docs)
    return chunks

import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DATA_DOCS_PATH = "data/docs"
DATA_CODE_PATH = "data/code"
VECTOR_STORE_PATH = "vector_store"

documents = []

# -----------------------------------
# Load documentation files (.pdf, .txt, .md)
# -----------------------------------
for file in os.listdir(DATA_DOCS_PATH):
    file_path = os.path.join(DATA_DOCS_PATH, file)
    ext = os.path.splitext(file)[1].lower()

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext in [".txt", ".md"]:
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        continue

    documents.extend(loader.load())

# -----------------------------------
# Load code files as plain text
# -----------------------------------
for file in os.listdir(DATA_CODE_PATH):
    file_path = os.path.join(DATA_CODE_PATH, file)
    ext = os.path.splitext(file)[1].lower()

    if ext in [".py", ".js", ".java", ".cpp", ".ts"]:
        loader = TextLoader(file_path, encoding="utf-8")
        documents.extend(loader.load())

print(f"Loaded {len(documents)} documents")

# -----------------------------------
# Split documents into chunks
# -----------------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} text chunks")

# -----------------------------------
# Create embeddings
# -----------------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -----------------------------------
# Create and save FAISS vector store
# -----------------------------------
db = FAISS.from_documents(chunks, embeddings)
db.save_local(VECTOR_STORE_PATH)

print("✅ FAISS vector store created successfully")

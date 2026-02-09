import streamlit as st

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

from langchain_core.prompts import PromptTemplate

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain


# ======================================================
# 🔹 CACHED LOADERS (CRITICAL FOR PERFORMANCE)
# ======================================================

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

@st.cache_resource
def load_vector_store():
    embeddings = load_embeddings()
    return FAISS.load_local(
        "vector_store",
        embeddings,
        allow_dangerous_deserialization=True
    )

@st.cache_resource
def load_llm():
    return OllamaLLM(model="llama3:8b")


embeddings = load_embeddings()
db = load_vector_store()
llm = load_llm()


# ======================================================
# 🔹 PROMPTS
# ======================================================

PROMPT_TEMPLATES = {
    "metadata": """
You are a senior technical documentation assistant.

Your task is to extract and generate structured project metadata
using ONLY the information present in the provided context.

STRICT RULES:
- Use ONLY the given context
- Do NOT infer or assume missing details
- Do NOT use JSON or bullet points
- Do NOT add explanations or commentary
- Use clear section headings
- Use the arrow symbol (→) exactly once per field
- If information is not explicitly available, write "Not Available"

Context:
{context}

Generate the metadata EXACTLY in the following format:

Project Name
→ ...

Purpose
→ ...

Technologies Used
→ ...

Key Components
→ ...

Input Data
→ ...

Output
→ ...
""",
    "qa": """
You are a technical question-answering assistant.

Your job is to answer the user's question using ONLY the information
present in the provided context.

STRICT RULES:
- Answer ONLY from the given context
- Be precise and factual
- Do NOT speculate or add external knowledge
- If the answer cannot be found in the context, reply with:
  "Not Available"
- Keep the answer concise (2–5 sentences maximum)

Context:
{context}

Question:
{input}

Answer:
"""
}


# ======================================================
# 🔹 LLM-BASED INTENT DETECTION
# ======================================================

INTENT_PROMPT = """
You are an intent classifier.

Choose METADATA ONLY if the user EXPLICITLY asks to generate or extract metadata.
Otherwise choose QA.

Respond with exactly one word:
METADATA or QA

User request:
{query}

Intent:
"""

METADATA_KEYWORDS = [
    "generate metadata",
    "extract metadata",
    "project metadata",
    "metadata for this project",
    "summarize metadata",
    "create metadata"
]


def detect_intent_llm(query: str) -> str:
    lowered = query.lower()

    # 1️⃣ Hard rule: explicit metadata request
    for keyword in METADATA_KEYWORDS:
        if keyword in lowered:
            return "metadata"

    # 2️⃣ LLM-based fallback
    response = llm.invoke(
        INTENT_PROMPT.format(query=query)
    ).strip().upper()

    if response == "METADATA":
        return "metadata"

    return "qa"


# ======================================================
# 🔹 RAG CHAIN BUILDER (CACHED)
# ======================================================

def get_prompt(prompt_type: str):
    return PromptTemplate(
        template=PROMPT_TEMPLATES[prompt_type],
        input_variables=["context", "input"]
    )


@st.cache_resource
def get_rag_chain(prompt_type: str):
    prompt = get_prompt(prompt_type)

    document_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=prompt
    )

    retriever = db.as_retriever(search_kwargs={"k": 4})

    return create_retrieval_chain(
        retriever=retriever,
        combine_docs_chain=document_chain
    )


# ======================================================
# 🔹 METADATA GENERATION
# ======================================================

def generate_metadata(query: str) -> str:
    chain = get_rag_chain("metadata")
    return chain.invoke({"input": query})["answer"]


# ======================================================
# 🔹 Q&A
# ======================================================

def answer_question(question: str) -> str:
    docs = db.similarity_search(question, k=4)

    if not docs:
        return "Not Available"

    chain = get_rag_chain("qa")
    return chain.invoke({"input": question})["answer"]

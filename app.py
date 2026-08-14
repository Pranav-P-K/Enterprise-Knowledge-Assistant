import streamlit as st
import os
from dotenv import load_dotenv
import tempfile
import shutil
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, AIMessage

# --- Configuration ---
st.set_page_config(page_title="Enterprise Knowledge Assistant", layout="wide")

# --- Session State Initialization ---
if 'messages' not in st.session_state:
    st.session_state.messages = []

# Automatically load existing vector store if it exists
if 'vector_store' not in st.session_state or st.session_state.vector_store is None:
    persist_dir = "./chroma_db"
    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        st.session_state.vector_store = Chroma(
            collection_name="enterprise_kb_v1",
            persist_directory=persist_dir,
            embedding_function=embeddings
        )
    else:
        st.session_state.vector_store = None

# --- API Key Setup ---
load_dotenv()
if not os.environ.get("GEMINI_API_KEY"):
    st.error("GEMINI_API_KEY not found in environment variables. Please check your .env file.")
    st.stop()

# --- Sidebar ---
with st.sidebar:
    st.title("⚙️ Settings")
    st.success("API Key loaded from environment!")
    
    st.markdown("---")
    st.markdown("**Features:**")
    st.markdown("✅ Upload PDFs")
    st.markdown("✅ Semantic Search (RAG)")
    st.markdown("✅ Conversation Memory")
    st.markdown("✅ Source Citations")

# --- Main App Logic ---

def process_documents(uploaded_files):
    """
    Handles the full RAG ingestion pipeline:
    1. Load PDFs
    2. Chunk text
    3. Generate embeddings
    4. Store in ChromaDB
    """
    if not uploaded_files:
        return None

    documents = []
    
    # Create a temporary directory to store uploaded files
    temp_dir = tempfile.mkdtemp()
    try:
        for file in uploaded_files:
            # Save uploaded file to temp location
            temp_file_path = os.path.join(temp_dir, file.name)
            with open(temp_file_path, "wb") as f:
                f.write(file.getvalue())
            
            # Load the document
            loader = PyPDFLoader(temp_file_path)
            docs = loader.load()
            
            # Fix metadata so citations show the original filename, not the temp path
            for doc in docs:
                doc.metadata["source"] = file.name
                
            documents.extend(docs)
        
        if not documents:
            st.error("No content found in uploaded PDFs.")
            return None
    finally:
        # Ignore errors on cleanup (especially useful on Windows with unreleased file handles)
        shutil.rmtree(temp_dir, ignore_errors=True)

    # 1. Chunking
    st.info("⚙️ Chunking documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, 
        chunk_overlap=100, 
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    st.success(f"✅ Created {len(chunks)} chunks.")

    # 2. Embeddings & Storage
    st.info("⚙️ Generating embeddings and indexing...")
    # Use local embeddings to avoid Gemini API rate limits
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    collection_name = "enterprise_kb_v1"
    persist_dir = "./chroma_db"
    
    # Clear old database to prevent duplicate stacking
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir, ignore_errors=True)

    # Create the vector store
    vector_store = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        collection_name=collection_name,
        persist_directory=persist_dir
    )
    
    st.success("✅ Knowledge base updated successfully!")
    return vector_store

# --- UI Layout ---

st.title("🏢 Enterprise Knowledge Assistant")
st.markdown("Upload your internal PDF documents (HR policies, financial reports, etc.) and ask questions with **citations** and **memory**.")

# 1. File Upload Section
uploaded_files = st.file_uploader(
    "Upload PDF Documents", 
    type="pdf", 
    accept_multiple_files=True,
    help="Select one or more PDF files to add to the knowledge base."
)

if uploaded_files:
    if st.button("Process & Index Documents"):
        with st.spinner("Processing documents... This may take a moment."):
            vector_store = process_documents(uploaded_files)
            if vector_store:
                st.session_state.vector_store = vector_store
                st.success("Documents are ready! You can now ask questions.")
            else:
                st.error("Failed to process documents.")

# Check if we have a vector store
if 'vector_store' not in st.session_state or st.session_state.vector_store is None:
    st.warning("👈 Please upload and process PDF documents to start chatting.")
    st.stop()

# 2. Chat Interface
st.divider()
st.subheader("💬 Chat with your Documents")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # If it's an assistant message, show citations if available
        if message["role"] == "assistant" and "citations" in message:
            with st.expander("📚 View Sources"):
                for cit in message["citations"]:
                    st.markdown(f"- **{cit['source']}** (Page {cit['page']})")

# Chat Input
if prompt := st.chat_input("Ask a question about the uploaded documents..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # --- RAG Retrieval & Generation ---
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # 1. Retrieve Context
                retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 3})
                context_docs = retriever.invoke(prompt)
                
                if not context_docs:
                    answer = "I couldn't find any relevant information in the uploaded documents."
                    citations = []
                else:
                    # Extract text for context
                    context_text = "\n\n".join([doc.page_content for doc in context_docs])
                    
                    # Extract metadata for citations
                    citations = [
                        {"source": doc.metadata.get("source", "Unknown"), "page": doc.metadata.get("page", "N/A")}
                        for doc in context_docs
                    ]

                    # 2. Build Chat History (Memory)
                    chat_history_str = ""
                    for msg in st.session_state.messages[:-1]: # Exclude current prompt
                        role = "User" if msg["role"] == "user" else "Assistant"
                        chat_history_str += f"{role}: {msg['content']}\n"

                    # 3. Construct Prompt
                    system_prompt = f"""
                    You are a helpful and precise assistant for an enterprise knowledge base.
                    
                    INSTRUCTIONS:
                    1. Answer the user's question using ONLY the provided context and chat history.
                    2. If the answer is not in the context, state clearly: "I cannot find the answer in the provided documents."
                    3. Do not make up information (hallucinate).
                    4. Be concise and professional.
                    
                    CHAT HISTORY:
                    {chat_history_str}
                    
                    RETRIEVED CONTEXT:
                    {context_text}
                    
                    CURRENT QUESTION:
                    {prompt}
                    """

                    # 4. Invoke LLM
                    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
                    response = llm.invoke(system_prompt)
                    answer = response.content[0]['text']

                # Display Answer
                st.markdown(answer)
                
                # Display Citations (if any)
                if citations:
                    with st.expander("📚 View Sources"):
                        for cit in citations:
                            st.markdown(f"- **{cit['source']}** (Page {cit['page']})")
                
                # Save to history with citations for later display
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": answer,
                    "citations": citations
                })

            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "ResourceExhausted" in error_msg or "quota" in error_msg.lower():
                    st.error("⚠️ Gemini API Rate Limit Exceeded. Please wait a minute before asking another question.")
                    content_msg = "Sorry, I've hit the Gemini API free-tier rate limit. Please wait about 60 seconds and try again."
                else:
                    st.error(f"An error occurred: {e}")
                    content_msg = f"Sorry, I encountered an error: {error_msg}"
                
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": content_msg,
                    "citations": []
                })
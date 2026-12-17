# pip install streamlit langchain langchain-google-genai beautifulsoup4 python-dotenv faiss-cpu

import os
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from html import escape
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from web_source import fetch_html
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain


load_dotenv()
DEFAULT_CHAT_MODELS = [
    "models/gemini-2.5-flash",
    "models/gemini-2.0-flash",
    "models/gemini-flash-latest",
]

PRIMARY_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "").strip()
if PRIMARY_CHAT_MODEL:
    CHAT_MODELS = [PRIMARY_CHAT_MODEL] + [m for m in DEFAULT_CHAT_MODELS if m != PRIMARY_CHAT_MODEL]
else:
    CHAT_MODELS = DEFAULT_CHAT_MODELS

# app config - MUST BE FIRST
st.set_page_config(
    page_title="WEBSITE QUERY ASSISTANT",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "# WEBSITE QUERY ASSISTANT\nA professional AI-powered website query tool built with LangChain & Google Gemini"
    }
)

# Custom CSS for Professional Styling
def add_custom_css():
    st.markdown("""
    <style>
        * {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        
        /* Main background - Clean professional white */
        .main {
            background-color: #f8f9fc;
        }
        
        /* Header styling - Professional blue */
        h1 {
            color: #1e3a8a !important;
            font-weight: 700 !important;
            font-size: 2.5rem !important;
            margin-bottom: 0.5rem !important;
            text-align: center !important;
            background: none !important;
            -webkit-text-fill-color: unset !important;
        }
        
        h2 {
            color: #1e3a8a !important;
            font-weight: 600 !important;
            font-size: 1.5rem !important;
        }
        
        h3, h4 {
            color: #1e3a8a !important;
        }
        
        /* Sidebar styling - Professional dark blue */
        [data-testid="stSidebar"] {
            background-color: #1e3a8a !important;
            padding-top: 2rem !important;
        }
        
        [data-testid="stSidebar"] h1, 
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] h4 {
            color: white !important;
            -webkit-text-fill-color: white !important;
            background: none !important;
        }
        
        [data-testid="stSidebar"] label {
            color: white !important;
            font-weight: 500 !important;
        }
        
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] li {
            color: white !important;
            font-weight: 500 !important;
        }
        
        [data-testid="stSidebar"] ul {
            color: white !important;
        }
        
        [data-testid="stSidebar"] ol {
            color: white !important;
        }
        
        /* Text input styling in sidebar */
        [data-testid="stSidebar"] .stTextInput>div>div>input {
            background-color: white !important;
            color: #000000 !important;
            border: 2px solid white !important;
            border-radius: 8px !important;
            padding: 12px !important;
            font-size: 1rem !important;
            font-weight: 500 !important;
        }
        
        [data-testid="stSidebar"] .stTextInput>div>div>input::placeholder {
            color: #a0aec0 !important;
            opacity: 1 !important;
        }
        
        [data-testid="stSidebar"] .stTextInput>div>div>input:focus {
            border-color: #ffffff !important;
            box-shadow: 0 0 10px rgba(255, 255, 255, 0.5) !important;
            background-color: white !important;
            color: #000000 !important;
        }
        
        /* Chat message styling */
        .stChatMessage {
            padding: 1.5rem !important;
            border-radius: 12px !important;
            margin-bottom: 1rem !important;
        }
        
        .stChatMessage[data-message-author="Assistant"] {
            background-color: #e0e7ff !important;
            border-left: 4px solid #1e3a8a !important;
        }
        
        .stChatMessage[data-message-author="You"] {
            background-color: #f0fdf4 !important;
            border-left: 4px solid #16a34a !important;
        }
        
        /* Info box styling */
        .stInfo {
            border-radius: 10px !important;
            padding: 1.5rem !important;
            border-left: 4px solid #1e3a8a !important;
            background-color: #eff6ff !important;
        }
        
        .stSuccess {
            border-radius: 10px !important;
            padding: 1.5rem !important;
            border-left: 4px solid #16a34a !important;
            background-color: #f0fdf4 !important;
        }
        
        .stWarning {
            border-radius: 10px !important;
            padding: 1.5rem !important;
            border-left: 4px solid #c2410c !important;
            background-color: #fff7ed !important;
        }
        
        /* Chat input styling */
        .stChatInputContainer {
            padding: 2rem 1rem !important;
            background: white !important;
        }
        
        .stChatInputContainer input {
            border-radius: 10px !important;
            border: 2px solid #cbd5e1 !important;
            padding: 12px !important;
            font-size: 1rem !important;
            background-color: white !important;
            color: #000000 !important;
            font-weight: 500 !important;
        }
        
        .stChatInputContainer input::placeholder {
            color: #94a3b8 !important;
            opacity: 1 !important;
        }
        
        .stChatInputContainer input:focus {
            border-color: #1e3a8a !important;
            box-shadow: 0 0 10px rgba(30, 58, 138, 0.2) !important;
            background-color: white !important;
            color: #000000 !important;
        }
        
        /* Ensure text visibility in inputs */
        input, input::selection, textarea, textarea::selection {
            color: #000000 !important;
            background-color: white !important;
        }
        
        /* Button styling */
        .stButton>button {
            background-color: #1e3a8a !important;
            color: white !important;
            font-weight: 600 !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 10px 20px !important;
            transition: all 0.3s ease !important;
            box-shadow: 0 2px 8px rgba(30, 58, 138, 0.2) !important;
        }
        
        .stButton>button:hover {
            background-color: #183a6f !important;
            transform: translateY(-2px) !important;
            box-shadow: 0 4px 12px rgba(30, 58, 138, 0.3) !important;
        }
        
        /* General text styling */
        p, label, span {
            color: #334155 !important;
        }
        
        /* Main container - Better alignment */
        .block-container {
            padding: 2rem 1rem !important;
            max-width: 1000px !important;
            margin: 0 auto !important;
        }
        
        /* Divider styling */
        hr {
            border-color: rgba(255, 255, 255, 0.2) !important;
        }
        
        [data-testid="stSidebar"] hr {
            border-color: rgba(255, 255, 255, 0.2) !important;
        }
    </style>
    """, unsafe_allow_html=True)

add_custom_css()

def get_vectorstore_from_url(url):
    # get the text in document form
    page = BeautifulSoup(fetch_html(url), "html.parser")
    document = [Document(page_content=page.get_text(" ", strip=True), metadata={"source": url})]
    
    # split the document into chunks
    text_splitter = RecursiveCharacterTextSplitter()
    document_chunks = text_splitter.split_documents(document)
    
    # create a vectorstore from the chunks using Google Generative AI Embeddings
    vector_store = FAISS.from_documents(document_chunks, GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"))

    return vector_store

def get_context_retriever_chain(vector_store):
    # Use direct retrieval to avoid an extra LLM query-rewrite call and keep responses fast.
    return vector_store.as_retriever(search_kwargs={"k": 4})
    
def get_conversational_rag_chain(retriever_chain, chat_model): 
    
    llm = ChatGoogleGenerativeAI(
        model=chat_model,
        temperature=0.7,
        top_p=0.85,
        top_k=40,
        max_output_tokens=512,
        max_retries=0,
        convert_system_message_to_human=True
    )
    
    prompt = ChatPromptTemplate.from_messages([
      ("system", "Answer the user's questions based on the below context:\n\n{context}"),
      MessagesPlaceholder(variable_name="chat_history"),
      ("user", "{input}"),
    ])
    
    stuff_documents_chain = create_stuff_documents_chain(llm,prompt)
    
    return create_retrieval_chain(retriever_chain, stuff_documents_chain)

def sanitize_chat_history(chat_history):
    """Ensure Gemini receives valid alternating Human/AI chat history."""
    cleaned_history = []

    for message in chat_history:
        if not isinstance(message, (HumanMessage, AIMessage)):
            continue

        content = getattr(message, "content", "")
        if not isinstance(content, str) or content.strip() == "":
            continue
        content = content.strip()

        if not cleaned_history:
            # Gemini chat history cannot start with an AI message.
            if isinstance(message, AIMessage):
                continue
            cleaned_history.append(HumanMessage(content=content))
            continue

        previous_is_human = isinstance(cleaned_history[-1], HumanMessage)
        current_is_human = isinstance(message, HumanMessage)

        if previous_is_human == current_is_human:
            # Merge consecutive same-role messages to preserve order while enforcing alternation.
            merged = f"{cleaned_history[-1].content}\n{content}"
            if current_is_human:
                cleaned_history[-1] = HumanMessage(content=merged)
            else:
                cleaned_history[-1] = AIMessage(content=merged)
        else:
            cleaned_history.append(message)

    return cleaned_history

def get_response(user_input, chat_history):
    retriever_chain = get_context_retriever_chain(st.session_state.vector_store)
    sanitized_history = sanitize_chat_history(chat_history)
    last_error = None

    for chat_model in CHAT_MODELS:
        try:
            conversation_rag_chain = get_conversational_rag_chain(retriever_chain, chat_model)
            response = conversation_rag_chain.invoke({
                "chat_history": sanitized_history,
                "input": user_input
            })
            return response.get("answer", "")
        except Exception as e:
            error_text = str(e).lower()
            last_error = e
            # Try the next model if this one is unavailable or quota-limited.
            if (
                "not found" in error_text
                or "not supported for generatecontent" in error_text
                or "429" in error_text
                or "resourceexhausted" in error_text
                or "quota exceeded" in error_text
            ):
                continue
            raise

    if last_error is not None:
        raise last_error
    raise RuntimeError("No chat model could generate a response.")

# Title with description
st.markdown("""
<div style='text-align: center; padding: 2rem 0;'>
    <h1 style='margin: 0; color: #1e3a8a;'>🤖 WEBSITE QUERY ASSISTANT</h1>
    <p style='color: #1e3a8a; font-size: 1.1rem; margin-top: 0.5rem; font-weight: 500;'>Intelligent Website Analysis & Chat</p>
    <p style='color: #64748b; font-size: 0.95rem; margin-top: 0.2rem;'>Ask questions about any website content powered by AI</p>
</div>
""", unsafe_allow_html=True)

# sidebar
with st.sidebar:
    st.markdown("#### ⚙️ Settings")
    
    website_url = st.text_input(
        "🌐 Website URL",
        placeholder="https://example.com",
        help="Enter the complete URL of the website you want to query"
    )
    
    st.divider()
    
    # Info section
    st.markdown("""
    #### 📋 How to use:
    1. Enter a website URL
    2. Wait for processing
    3. Ask questions about the content
    4. Get instant AI-powered answers
    """)
    
    st.divider()
    st.markdown("""
    <div style='font-size: 0.85rem; color: #e0e7ff; line-height: 1.6;'>
    <strong>Built with:</strong><br>
    • LangChain & Streamlit<br>
    • Google Gemini Flash<br>
    • Web Analysis & RAG
    </div>
    """, unsafe_allow_html=True)

if website_url is None or website_url == "":
    # Welcome screen
    st.markdown("""
    <div style='text-align: center; padding: 2rem 1rem; max-width: 700px; margin: 3rem auto 0;'>
        <div style='font-size: 5rem; margin-bottom: 2rem;'>🚀</div>
        <h2 style='color: #1e3a8a; margin-bottom: 1rem; font-size: 2rem;'>Welcome to Website Query Assistant</h2>
        <p style='font-size: 1.05rem; color: #475569; margin-bottom: 2rem; line-height: 1.6;'>
            Enter a website URL in the sidebar to get started with intelligent website analysis and AI-powered conversations
        </p>
        <div style='background: white; padding: 2rem; border-radius: 12px; text-align: left; border: 1px solid #e2e8f0; box-shadow: 0 2px 8px rgba(0,0,0,0.05);'>
            <h4 style='color: #1e3a8a; margin-bottom: 1rem;'>✨ Features</h4>
            <ul style='color: #475569; line-height: 1.8; margin: 0; padding-left: 1.5rem;'>
                <li>📄 Analyze any website's content instantly</li>
                <li>🤖 Ask AI-powered questions about the content</li>
                <li>💬 Maintain full conversation history</li>
                <li>⚡ Fast and accurate responses powered by Google Gemini</li>
                <li>🔒 Secure and private processing</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.info("👈 **Getting Started:** Please enter a website URL in the sidebar to begin")

else:
    # session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if st.session_state.get("loaded_website_url") != website_url:
        st.session_state.loaded_website_url = None
        st.session_state.chat_history = []
        if "vector_store" in st.session_state:
            del st.session_state.vector_store
    if "vector_store" not in st.session_state:
        with st.spinner("🔄 Loading and processing website..."):
            try:
                st.session_state.vector_store = get_vectorstore_from_url(website_url)
                st.session_state.loaded_website_url = website_url
                st.success("✅ Website loaded successfully!")
            except Exception as e:
                st.error("Could not index the page. Use a direct public HTTPS HTML URL and check model access.")
                st.stop()

    # Chat display with better styling
    st.markdown("""
    <div style='border-radius: 12px; padding: 1rem; background: white; margin-bottom: 2rem; border: 1px solid #e2e8f0;'>
        <div style='display: flex; align-items: center; gap: 0.8rem;'>
            <span style='font-size: 1.2rem;'>📌</span>
            <div>
                <span style='color: #1e3a8a; font-weight: 600;'>Current Website:</span><br>
                <span style='color: #475569; font-size: 0.9rem; word-break: break-all;'>""" + escape(website_url) + """</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Chat messages container
    st.markdown("<div style='margin-bottom: 2rem;'>", unsafe_allow_html=True)
    if len(st.session_state.chat_history) == 0:
        with st.chat_message("Assistant", avatar="🤖"):
            st.markdown("Hello! 👋 I'm here to help you learn about this website. Ask me anything about its content!")
    for i, message in enumerate(st.session_state.chat_history):
        if isinstance(message, AIMessage):
            with st.chat_message("Assistant", avatar="🤖"):
                st.markdown(message.content)
        elif isinstance(message, HumanMessage):
            with st.chat_message("You", avatar="👤"):
                st.markdown(message.content)
    st.markdown("</div>", unsafe_allow_html=True)

    # user input
    user_query = st.chat_input(
        "💬 Ask me anything about the website...",
        max_chars=1000
    )
    
    if user_query is not None and user_query.strip() != "":
        # Always show the user's message immediately, even if backend call fails.
        st.session_state.chat_history.append(HumanMessage(content=user_query))

        with st.spinner("🤔 Thinking..."):
            try:
                response = get_response(user_query, st.session_state.chat_history[:-1])
                if not isinstance(response, str) or response.strip() == "":
                    response = "I could not generate an answer for that question. Please try rephrasing it."
            except Exception as e:
                error_text = str(e)
                if "429" in error_text or "ResourceExhausted" in error_text or "Quota exceeded" in error_text:
                    response = (
                        "❌ Gemini quota exceeded for the selected chat model. "
                        "Please wait and retry, or set `GEMINI_CHAT_MODEL=models/gemini-2.5-flash` in `.env`."
                    )
                elif "not found" in error_text or "not supported for generatecontent" in error_text:
                    response = (
                        "❌ Selected Gemini chat model is unavailable. "
                        "Set `GEMINI_CHAT_MODEL=models/gemini-2.5-flash` in `.env`."
                    )
                else:
                    response = "Unable to generate an answer. Check model configuration."

        st.session_state.chat_history.append(AIMessage(content=response))
        st.rerun()

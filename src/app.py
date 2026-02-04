from __future__ import annotations

import streamlit as st

from langchain_core.messages import AIMessage, HumanMessage

from rag.config import get_settings
from rag.embeddings import get_embeddings
from rag.qa import append_history, build_rag_chain
from rag.vectorstore import get_vectorstore

st.set_page_config(page_title="Jarvis RAG Chat", page_icon="💬")

settings = get_settings()

st.title("Jarvis-like RAG Chatbot")

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.subheader("Settings")
    st.write("Using Ollama model:")
    st.code(settings.ollama_model)
    st.write("Embedding model:")
    st.code(settings.ollama_embed_model)
    st.write("Pinecone index:")
    st.code(settings.pinecone_index_name)
    st.divider()
    if st.button("Clear chat"):
        st.session_state.history = []
        st.experimental_rerun()

for message in st.session_state.history:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.write(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.write(message.content)

prompt = st.chat_input("Ask a question about your documents...")

if prompt:
    with st.chat_message("user"):
        st.write(prompt)

    st.session_state.history = append_history(st.session_state.history, "user", prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            embeddings = get_embeddings()
            vectorstore = get_vectorstore(embeddings)
            retriever = vectorstore.as_retriever(search_kwargs={"k": settings.rag_top_k})
            chain = build_rag_chain(retriever)
            answer = chain.invoke(
                {
                    "question": prompt,
                    "history": st.session_state.history,
                }
            )
            st.write(answer)

    st.session_state.history = append_history(st.session_state.history, "assistant", answer)

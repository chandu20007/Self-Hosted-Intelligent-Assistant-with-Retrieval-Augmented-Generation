from __future__ import annotations

from typing import List

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama

from rag.config import get_settings

SYSTEM_PROMPT = (
    "You are a precise assistant. Use the provided context to answer. "
    "If the answer is not in the context, say you don't know."
)


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(retriever):
    settings = get_settings()
    llm = ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("history"),
            (
                "human",
                "Question: {question}\n\nContext:\n{context}",
            ),
        ]
    )

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
            "history": lambda x: x["history"],
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


def append_history(history: List, role: str, content: str) -> List:
    if role == "user":
        history.append(HumanMessage(content=content))
    else:
        history.append(AIMessage(content=content))
    return history

import streamlit as st
from uuid import uuid4

from ingestion import load_chunks
from store import load_vector_store, get_session_history
from retriever import create_doc_chain, create_retriever_with_reranker

from store import (
    init_sessions_table,
    import_existing_sessions,
    create_session,
    get_sessions,
    update_session_activity,
)

st.set_page_config(
    page_title="Document Assistant",
    page_icon="📚",
    layout="wide",
)


# --------------------------------------------------
# Initialize session manager
# --------------------------------------------------


@st.cache_resource
def initialize_session_manager():
    init_sessions_table()
    import_existing_sessions()


initialize_session_manager()


# --------------------------------------------------
# Initialize RAG chain
# --------------------------------------------------


@st.cache_resource
def initialize_chain():
    chunks = load_chunks()
    store = load_vector_store()
    retriever = create_retriever_with_reranker(store, chunks)

    return create_doc_chain(retriever)


chain = initialize_chain()


# --------------------------------------------------
# Initialize current session ID
# --------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid4())


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:
    st.title("📚 Document Assistant")

    if st.button("＋ New Chat", use_container_width=True):
        st.session_state.session_id = str(uuid4())
        st.rerun()

    st.divider()

    st.subheader("Previous Chats")

    sessions = get_sessions()

    if not sessions:
        st.caption("No previous chats yet.")

    for session_id, title in sessions:
        is_active = session_id == st.session_state.session_id

        label = f"● {title}" if is_active else title

        if st.button(
            label,
            key=f"session_{session_id}",
            use_container_width=True,
        ):
            st.session_state.session_id = session_id
            st.rerun()

    st.divider()

    language = st.selectbox(
        "Response language",
        ["English", "Farsi"],
    )


# --------------------------------------------------
# Main chat interface
# --------------------------------------------------

st.title("Document Assistant")
st.caption("Ask questions about your documents.")


history = get_session_history(st.session_state.session_id)

for message in history.messages:
    if message.type not in ("human", "ai"):
        continue

    role = "user" if message.type == "human" else "assistant"

    with st.chat_message(role):
        st.markdown(message.content)


# --------------------------------------------------
# Chat input
# --------------------------------------------------

if prompt := st.chat_input("Ask something about your documents..."):

    with st.chat_message("user"):
        st.markdown(prompt)

    create_session(
        st.session_state.session_id,
        prompt,
    )

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = chain.invoke(
                {
                    "input": prompt,
                    "language": language.lower(),
                },
                config={
                    "configurable": {
                        "session_id": st.session_state.session_id,
                    }
                },
            )

            answer = response["answer"]
            st.markdown(answer)

    update_session_activity(st.session_state.session_id)

    st.rerun()

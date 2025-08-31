# app.py
import streamlit as st
from loader import get_transcript_from_video     # filename should match: loader.py
from rag import prepare_documents, load_vectorstore, run_query, model, template  # import model/template here

st.set_page_config(page_title="YouTube Video Chatbot", page_icon="🤖", layout="wide")
st.title("YouTube Video Chat Assistant 🤖")
st.markdown(
    "Chat with an AI about any YouTube video.\n\n"
    "Provide the video ID and ask questions based on the transcript."
)

# --- Sidebar ---
video_id = st.sidebar.text_input("Enter YouTube Video ID", "")
load_video_btn = st.sidebar.button("Load Video Transcript")

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Load transcript & Vector store ---
if load_video_btn and video_id:
    with st.spinner("Fetching transcript and building vector store..."):
        try:
            full_text = get_transcript_from_video(video_id)
            if not full_text.strip():
                st.error("Transcript is empty or could not be parsed.")
            else:
                docs = prepare_documents(full_text, video_id)
                st.session_state.vector_store = load_vectorstore(docs)
                st.session_state.chat_history = []  # reset history on new video
                st.success("Vector store ready! Start chatting below.")
        except Exception as e:
            st.error(f"Failed to load transcript: {e}")

# --- Chat UI ---
if st.session_state.vector_store:
    # display history in chat format
    for user_msg, ai_msg in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(user_msg)
        with st.chat_message("assistant"):
            st.markdown(ai_msg)

    # user input
    user_input = st.chat_input("Ask a question about the video...")
    if user_input:
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.spinner("Thinking..."):
            try:
                response = run_query(
                    model=model,
                    vector_store=st.session_state.vector_store,
                    template=template,
                    user_input=user_input,
                    chat_history=st.session_state.chat_history,
                )
            except Exception as e:
                response = f"Sorry, something went wrong: {e}"

        with st.chat_message("assistant"):
            st.markdown(response)

        st.session_state.chat_history.append((user_input, response))

    # Exit / reset
    if st.sidebar.button("Exit Chat"):
        st.session_state.chat_history = []
        st.session_state.vector_store = None
        st.success("Chat exited. You can load another video.")
else:
    st.info("Enter a YouTube video ID in the sidebar and click **Load Video Transcript** to begin.")

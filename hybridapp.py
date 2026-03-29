import streamlit as st
import os
from dotenv import load_dotenv
from rag_system import HybridRAGSystem

# Load environment variables
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

st.set_page_config(page_title="Hybrid RAG Chatbot", page_icon="🤖")
st.title("📄 Chat with your PDFs using Hybrid RAG")

# File uploader
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

# Initialize RAG system once
if "rag" not in st.session_state:
    st.session_state.rag = None

# Process the uploaded file
if uploaded_file and st.button("Process PDF"):
    with st.spinner("Loading and processing PDF..."):
        # Save temporarily
        file_path = os.path.join("temp", uploaded_file.name)
        os.makedirs("temp", exist_ok=True)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Create and load Hybrid RAG system
        rag = HybridRAGSystem(api_key=api_key)
        rag.load_and_process_documents(file_path)
        st.session_state.rag = rag
        st.success("Document processed successfully!")

# Question input and response
# Ensure the file is still present
if uploaded_file is None and st.session_state.rag is not None:
    st.warning("You removed the PDF. Please upload and process a file again.")
    st.session_state.rag = None

# If RAG is still active
if st.session_state.rag:
    user_query = st.text_input("Ask a question from the document")
    if user_query:
        with st.spinner("Generating response..."):
            answer = st.session_state.rag.generate_response(user_query)
            st.markdown(f"**Answer:** {answer}")

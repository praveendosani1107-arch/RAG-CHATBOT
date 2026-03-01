import streamlit as st
from pypdf import PdfReader

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate


# ---------------- PDF TEXT EXTRACTION ---------------- #

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text


# ---------------- TEXT CHUNKING ---------------- #

def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    return splitter.split_text(text)


# ---------------- VECTOR STORE (LOCAL EMBEDDINGS) ---------------- #

def create_vector_store(text_chunks):

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)

    return vector_store


# ---------------- QA CHAIN ---------------- #

def get_conversational_chain(api_key):

    prompt_template = """
    Answer the question using the given context.
    If answer is not in context, say:
    "Answer not available in context."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    model = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash-latest",
        google_api_key=api_key,
        temperature=0.3
    )

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    chain = load_qa_chain(
        model,
        chain_type="stuff",
        prompt=prompt
    )

    return chain


# ---------------- HANDLE QUESTION ---------------- #

def handle_user_question(user_question, api_key):

    if "vector_store" not in st.session_state:
        st.warning("Please upload and process a PDF first.")
        return None

    docs = st.session_state.vector_store.similarity_search(user_question)

    chain = get_conversational_chain(api_key)

    response = chain(
        {"input_documents": docs, "question": user_question},
        return_only_outputs=True
    )

    return response["output_text"]


# ---------------- MAIN ---------------- #

def main():

    st.set_page_config(page_title="PDF RAG ChatBot", page_icon="🤖")

    st.title("📄 PDF RAG ChatBot")

    api_key = st.text_input("Enter Google API Key", type="password")

    pdf_docs = st.file_uploader(
        "Upload PDF Files",
        accept_multiple_files=True
    )

    if st.button("Process PDF"):

        if not pdf_docs:
            st.warning("Upload at least one PDF.")
            return

        raw_text = get_pdf_text(pdf_docs)
        text_chunks = get_text_chunks(raw_text)

        vector_store = create_vector_store(text_chunks)

        st.session_state.vector_store = vector_store

        st.success("PDF processed successfully!")

    user_question = st.text_input("Ask a question from the PDF")

    if st.button("Submit Question"):

        if not api_key:
            st.warning("Enter Google API Key.")
            return

        if user_question:
            response = handle_user_question(user_question, api_key)

            if response:
                st.write("### 📌 Answer:")
                st.write(response)


if __name__ == "__main__":
    main()
import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from dotenv import load_dotenv

load_dotenv()

#Langsmith Tracking
if os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = "RAG_DOC"

if os.getenv("HUGGINGFACE_API_KEY"):
    os.environ["HUGGINGFACE_API_KEY"] = os.getenv("HUGGINGFACE_API_KEY")

groq_api_key  = os.getenv("GROQ_API_KEY")
if groq_api_key:
    os.environ["GROQ_API_KEY"] = groq_api_key
#os.environ["HUGGINGFACE_API_KEY"] = os.getenv("HUGGINGFACE_API_KEY")

#groq_api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(
    groq_api_key = groq_api_key,
    model_name = "openai/gpt-oss-120b"
)

prompt = ChatPromptTemplate.from_template(
    """
    Answer the question based on the provided context only.
    Please provide most accurate response based on the question
    <context>
    {context}
    <context>

    Question:{input}
    """
)

def create_vector_embedding():
    if "vectors" not in st.session_state:
        st.session_state.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        st.session_state.loader = PyPDFDirectoryLoader("Research_paper")
        st.session_state.docs = st.session_state.loader.load()
        st.session_state.split = RecursiveCharacterTextSplitter(chunk_size =5000, chunk_overlap = 400)
        st.session_state.final_doc = st.session_state.split.split_documents(st.session_state.docs[:50])
        st.session_state.vectors = FAISS.from_documents(st.session_state.final_doc,st.session_state.embeddings)

st.write("RAG Document Q&A with GROQ_AI")
st.write("""Attention is all you need and Large Language Model will get inserted if u press ---> Document Embedding.
 Ask the Questions based on that.""")
if st.button("Document Embedding"):
    create_vector_embedding()
    st.write("Vector database is ready, Start the searching:")
user_input = st.text_input("Ask the questions")

import time

if user_input:
    if "vectors" not in st.session_state:
        st.warning("Please click 'Document Embedding' first.")
    else:
        document_chain = create_stuff_documents_chain(llm,prompt)
        retriver = st.session_state.vectors.as_retriever()
        retrieval_chain = create_retrieval_chain(retriver, document_chain)

        start=time.process_time()
        response=retrieval_chain.invoke({'input':user_input})
        print(f"Response time :{time.process_time()-start}")

        st.write(response['answer'])

        # With a streamlit expander
        with st.expander("Document Similarity Search"):
            for i,doc in enumerate(response['context']):
                st.write(doc.page_content)
                st.write("------------------------------------------------------------")
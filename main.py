# main.py
import os
import hashlib
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from better_profanity import Profanity
from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
import pandas as pd

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

@dataclass
class RAGConfig:
    model_name: str = os.getenv("OLLAMA_MODEL", "deepseek-r1:1.5b")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", 1000))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", 200))
    cache_expiry: int = int(os.getenv("CACHE_EXPIRY", 3600))
    profanity_threshold: float = float(os.getenv("PROFANITY_THRESHOLD", 0.7))

class SemanticCache:
    def __init__(self, expiry: int):
        self.cache = {}
        self.expiry = expiry
    
    def get(self, key: str) -> Optional[str]:
        if key in self.cache:
            value, timestamp = self.cache[key]
            if time.time() - timestamp < self.expiry:
                return value
            else:
                del self.cache[key]
        return None
    
    def set(self, key: str, value: str):
        self.cache[key] = (value, time.time())

class SecurityGuardrails:
    def __init__(self):
        self.analyzer = AnalyzerEngine()
        self.anonymizer = AnonymizerEngine()
        self.pii_entities = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD"]
        self.profanity = Profanity()
    
    def anonymize_pii(self, text: str) -> str:
        results = self.analyzer.analyze(text=text, entities=self.pii_entities, language='en')
        anonymized = self.anonymizer.anonymize(
            text=text,
            analyzer_results=results,
            operators={"DEFAULT": OperatorConfig("replace", {"new_value": "<REDACTED>"})}
        )
        return anonymized.text
    
    def check_profanity(self, text: str) -> bool:
        return self.profanity.contains_profanity(text)

class RAGSystem:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.vectorstore = None
        self.retriever = None
        self.llm = Ollama(model=config.model_name, temperature=0.1)
        self.embeddings = HuggingFaceEmbeddings(model_name=config.embedding_model)
        self.cache = SemanticCache(config.cache_expiry)
        self.security = SecurityGuardrails()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap
        )
        self.setup_prompt()
    
    def setup_prompt(self):
        template = """Answer the question based only on the following context:
        {context}

        Question: {question}
        Answer:"""
        self.prompt = ChatPromptTemplate.from_template(template)
    
    def ingest_documents(self, pdf_files: List[Any]) -> str:
        documents = []
        for uploaded_file in pdf_files:
            # Create a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            try:
                # Now use the temp file path with PyPDFLoader
                loader = PyPDFLoader(tmp_file_path)
                docs = loader.load()
                documents.extend(docs)
            finally:
                # Clean up: delete temp file
                os.unlink(tmp_file_path)
        
        if not documents:
            return "No documents processed"
        
        splits = self.text_splitter.split_documents(documents)
        self.vectorstore = FAISS.from_documents(splits, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})
        return f"Processed {len(splits)} document chunks"
    
    def _get_cache_key(self, query: str) -> str:
        return hashlib.md5(query.encode()).hexdigest()
    
    def _generate_response(self, query: str) -> str:
        if not self.retriever:
            return "Please upload documents first"
        
        # Security checks
        if self.security.check_profanity(query):
            return "Inappropriate content detected. Please rephrase your question."
        
        # Build RAG chain
        rag_chain = (
            {"context": self.retriever, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
        
        response = rag_chain.invoke(query)
        return self.security.anonymize_pii(response)
    
    def query(self, query: str) -> str:
        cache_key = self._get_cache_key(query)
        
        # Check cache
        cached = self.cache.get(cache_key)
        if cached:
            return cached
        
        # Generate new response
        response = self._generate_response(query)
        self.cache.set(cache_key, response)
        return response

# Evaluation setup
def setup_evaluation():
    answer_relevancy_metric = AnswerRelevancyMetric(threshold=0.5)
    faithfulness_metric = FaithfulnessMetric(threshold=0.5)
    return [answer_relevancy_metric, faithfulness_metric]

def run_evaluation(query: str, actual_output: str, expected_output: str, context: List[str]):
    test_case = LLMTestCase(
        input=query,
        actual_output=actual_output,
        expected_output=expected_output,
        context=context
    )
    metrics = setup_evaluation()
    results = evaluate(test_case, metrics)
    return results

# Streamlit UI
def main():
    st.set_page_config(page_title="PDF Based RAG Chatbot", layout="wide")
    st.title("PDF Based RAG Chatbot with Evaluation")
    
    # Initialize RAG system
    if 'rag_system' not in st.session_state:
        config = RAGConfig()
        st.session_state.rag_system = RAGSystem(config)
        st.session_state.chat_history = []
    
    rag = st.session_state.rag_system
    
    # Sidebar
    with st.sidebar:
        st.header("Document Ingestion")
        uploaded_files = st.file_uploader(
            "Upload PDFs", 
            type="pdf", 
            accept_multiple_files=True,
            help="Upload PDF documents to build knowledge base"
        )
        
        if uploaded_files:
            with st.spinner("Uploading document and processing"):
                status = rag.ingest_documents(uploaded_files)
                st.success(status)
        
        st.markdown("---")
        st.subheader("System Info")
        st.write(f"**Model**: {rag.config.model_name}")
        st.write(f"**Embeddings**: {rag.config.embedding_model}")
        st.write(f"**Cache Expiry**: {rag.config.cache_expiry}s")
    
    # Main chat interface
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("Chat")
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        if prompt := st.chat_input("Ask a question"):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = rag.query(prompt)
                    st.markdown(response)
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
    
    with col2:
        st.subheader("Evaluation")
        if st.button("Run Evaluation", help="Evaluate last response"):
            if len(st.session_state.chat_history) >= 2:
                last_query = st.session_state.chat_history[-2]["content"]
                last_response = st.session_state.chat_history[-1]["content"]
                context = [doc.page_content for doc in rag.retriever.get_relevant_documents(last_query)]
                
                with st.spinner("Evaluation started"):
                    try:
                        results = run_evaluation(
                            query=last_query,
                            actual_output=last_response,
                            expected_output="Relevant answer based on context",
                            context=context
                        )
                        st.json(results)
                    except Exception as e:
                        st.error(f"Evaluation failed: {str(e)}")
            else:
                st.warning("Need at least one Q&A pair to evaluate")

if __name__ == "__main__":
    main()
import os
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()


class ResumeRAG:
    def __init__(self, resume_path: str, persist_dir: str = "./chroma_db"):
        self.persist_dir = persist_dir

        self.llm = ChatNVIDIA(
            model="meta/llama-3.1-8b-instruct",
            api_key=os.getenv("NVIDIA_API_KEY"),
            temperature=0.2,
            top_p=0.7,
            max_tokens=1024,
        )

        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.documents = self._load_documents(resume_path)
        self.vectorstore = self._create_vectorstore()
        self.rag_chain = self._build_rag_chain()

    def _load_documents(self, resume_path: str):
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"Resume not found: {resume_path}")

        loader = PyPDFLoader(resume_path) if resume_path.endswith(".pdf") else TextLoader(resume_path, encoding="utf-8")
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(documents)
        print(f"✓ Loaded and split resume into {len(chunks)} chunks")
        return chunks

    def _create_vectorstore(self):
        vectorstore = Chroma.from_documents(
            documents=self.documents,
            embedding=self.embeddings,
            persist_directory=self.persist_dir
        )
        print(f"✓ Vector store created at {self.persist_dir}")
        return vectorstore

    def _build_rag_chain(self):
        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        )

        prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant answering questions about a resume.
Use only the context below to answer. If the answer is not in the context, say so.

Context:
{context}

Question: {question}

Answer:""")

        def format_docs(docs):
            self._last_sources = docs
            return "\n\n".join(doc.page_content for doc in docs)

        chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain

    def query(self, question: str) -> dict:
        """Non-streaming query — returns full answer at once (used by /query endpoint)"""
        self._last_sources = []
        answer = self.rag_chain.invoke(question)
        return {
            "answer": answer,
            "sources": self._last_sources
        }

    def stream_query(self, question: str):
        """Streaming generator — yields chunks one by one (used by /stream endpoint)"""
        self._last_sources = []
        for chunk in self.rag_chain.stream(question):
            yield chunk

    def interactive_chat(self):
        """CLI chat with streaming output"""
        print("\n" + "=" * 60)
        print("Resume RAG — Interactive Chat")
        print("Type 'exit' to quit")
        print("=" * 60 + "\n")

        while True:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if question.lower() in ("exit", "quit"):
                print("Goodbye!")
                break
            if not question:
                continue

            print("\nAssistant: ", flush=True)
            try:
                for chunk in self.stream_query(question):
                    print(chunk, end="", flush=True)
                print()
                print("\n[Sources]")
                for doc in self._last_sources:
                    source = doc.metadata.get("source", "Unknown")
                    page = doc.metadata.get("page", "")
                    page_info = f" (page {page + 1})" if page != "" else ""
                    print(f"  - {source}{page_info}")
                print()
            except Exception as e:
                print(f"\n⚠ Error: {e}\n")


if __name__ == "__main__":
    resume_path = "resume.pdf"

    if not os.path.exists(resume_path):
        print(f"Error: '{resume_path}' not found.")
        exit(1)

    rag = ResumeRAG(resume_path)
    rag.interactive_chat()
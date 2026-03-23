#!/usr/bin/env python3
"""
Utility to rebuild the vector database from the command line.
Use this when you update your resume and want to refresh the DB
without starting the API server.

Usage:
    python rebuild_db.py              # uses resume.pdf by default
    python rebuild_db.py resume.txt   # use a different file
"""
import os
import sys
import shutil
from dotenv import load_dotenv

load_dotenv()


def rebuild_database(resume_path: str, persist_dir: str = "./chroma_db"):
    """Delete old DB and rebuild from resume"""
    from rag_pipeline import ResumeRAG

    # Remove old database
    if os.path.exists(persist_dir):
        print(f"🗑️  Removing old database at {persist_dir}...")
        shutil.rmtree(persist_dir)

    print(f"🔄 Rebuilding vector database from {resume_path}...")
    rag = ResumeRAG(resume_path, persist_dir)
    print("✅ Database rebuilt successfully!")
    return rag   # ← return so we can reuse it for the test query below


if __name__ == "__main__":
    resume_path = sys.argv[1] if len(sys.argv) > 1 else "resume.pdf"

    if not os.path.exists(resume_path):
        print(f"❌ Error: {resume_path} not found!")
        sys.exit(1)

    # Rebuild and reuse the same instance (no double load)
    rag = rebuild_database(resume_path)

    # Quick sanity-check query
    print("\n🧪 Running test query...")
    result = rag.query("What is the content of this document?")
    print(f"✓ Test query successful:\n{result['answer'][:200]}...")
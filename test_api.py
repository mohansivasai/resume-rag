import requests
import json

BASE_URL = "http://localhost:8000"


def check_health():
    """Check if API is healthy"""
    response = requests.get(f"{BASE_URL}/health")
    print("Health Check:", response.json())


def get_info():
    """Get RAG system info"""
    response = requests.get(f"{BASE_URL}/info")
    print("System Info:", json.dumps(response.json(), indent=2))


def query_resume(question: str):
    """Query the resume"""
    response = requests.post(
        f"{BASE_URL}/query",
        json={"question": question}
    )
    result = response.json()
    print(f"\n❓ Question: {question}")
    print(f"✓ Answer: {result['answer']}\n")
    print("📄 Sources:")
    for source in result["sources"]:
        print(f"  • {source['source']} - {source['content'][:100]}...")


def stream_query(question: str):
    """Stream query response"""
    print(f"\n❓ Question: {question}")
    print("✓ Answer: ", end="", flush=True)

    response = requests.post(
        f"{BASE_URL}/stream",
        json={"question": question},
        stream=True
    )

    for chunk in response.iter_content(decode_unicode=True):
        if chunk:
            print(chunk, end="", flush=True)
    print("\n")


if __name__ == "__main__":
    import sys

    # Check server is running
    try:
        check_health()
    except requests.exceptions.ConnectionError:
        print("❌ API server is not running!")
        print("Start it with: python api.py")
        sys.exit(1)

    # Get system info
    print("\n" + "="*60)
    get_info()

    # Example queries
    print("\n" + "="*60)
    test_questions = [
        "What are my key skills?",
        "What companies have I worked for?",
    ]

    for question in test_questions:
        query_resume(question)

    # Stream example
    print("\n" + "="*60)
    stream_query("Tell me about my professional experience")

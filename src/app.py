"""
app.py — simple interactive CLI for the RAG assistant.
Run: python src/app.py
"""
from generate import ask

def main():
    print("RAG Research Assistant — type 'exit' to quit\n")
    while True:
        q = input("Q: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        result = ask(q)
        print(f"\nA: {result['answer']}")
        print(f"Sources: {result['sources']}\n")

if __name__ == "__main__":
    main()
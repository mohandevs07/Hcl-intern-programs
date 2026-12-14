
from common import *

file_path = choose_file()

if not file_path:
    raise SystemExit("No file selected.")

text = extract_text(file_path)

if not text.strip():
    raise SystemExit("No selectable text found.")

print("\nDocument loaded successfully!")

while True:

    question = input("\nAsk a question (or type exit): ")

    if question.lower() == "exit":
        break

    prompt = f"""
You are an intelligent document assistant.

Answer the user's question using only the
provided document.

DOCUMENT:
{text[:18000]}

QUESTION:
{question}

Instructions:
1. Answer directly.
2. Use simple language.
3. Do not invent information.
4. If the answer is missing, say so.
"""

    try:
        answer = ask_qwen(prompt)

        print("\nANSWER:")
        print(answer)

    except Exception as error:
        print("Error:", error)

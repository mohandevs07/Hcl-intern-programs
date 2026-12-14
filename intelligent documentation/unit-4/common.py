
import requests
import fitz
import os
import json

OLLAMA_URL = "http://localhost:11434"

TEXT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"


def extract_text(file_path):

    text = ""

    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":

        document = fitz.open(file_path)

        for page_number, page in enumerate(document, start=1):
            text += f"\n\n--- PAGE {page_number} ---\n"
            text += page.get_text()

    elif extension in [".txt", ".md"]:

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

    else:
        raise ValueError("Select a PDF, TXT or MD file.")

    return text


def ask_qwen(prompt):

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": TEXT_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False
        },
        timeout=600
    )

    response.raise_for_status()

    return response.json()["message"]["content"]


def ask_qwen_json(prompt):

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": TEXT_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "format": "json",
            "stream": False
        },
        timeout=600
    )

    response.raise_for_status()

    result = response.json()["message"]["content"]

    # Verify that the model returned valid JSON
    json.loads(result)

    return result


def choose_file():

    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()

    file_path = filedialog.askopenfilename(
        filetypes=[
            ("Supported documents", "*.pdf *.txt *.md")
        ]
    )

    root.destroy()

    return file_path


def save_output(file_path, content):

    with open(file_path, "w", encoding="utf-8") as file:
        file.write(content)

    print("\nOutput saved successfully:")
    print(file_path)


def output_path(file_path, suffix):

    folder = os.path.dirname(file_path)
    name = os.path.splitext(os.path.basename(file_path))[0]

    return os.path.join(folder, name + suffix)

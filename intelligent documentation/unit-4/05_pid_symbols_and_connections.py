
from common import *

file_path = choose_file()

if not file_path:
    raise SystemExit("No file selected.")

text = extract_text(file_path)

if not text.strip():
    raise SystemExit("No selectable text found.")

prompt = f"""
You are a Piping and Instrumentation Diagram
(P&ID) information extraction assistant.

Identify equipment, instruments, valves and
connections mentioned in the document text.

Return JSON:

{{
    "equipment": [
        {{
            "tag": "",
            "type": "",
            "description": ""
        }}
    ],
    "instruments": [
        {{
            "tag": "",
            "type": "",
            "description": ""
        }}
    ],
    "valves": [
        {{
            "tag": "",
            "type": ""
        }}
    ],
    "connections": [
        {{
            "from": "",
            "to": "",
            "connection_type": ""
        }}
    ],
    "uncertain_items": []
}}

Only report connections supported by the document text.
Do not guess missing connections.

DOCUMENT:
{text[:18000]}
"""

try:
    result = ask_qwen_json(prompt)

    save_output(
        output_path(file_path, "_pid.json"),
        result
    )

    print(result)

except Exception as error:
    print("Error:", error)

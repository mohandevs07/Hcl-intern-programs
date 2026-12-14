
from common import *

file_path = choose_file()

if not file_path:
    raise SystemExit("No file selected.")

text = extract_text(file_path)

if not text.strip():
    raise SystemExit(
        "No selectable text found in this document."
    )

prompt = f"""
You are an engineering drawing information extraction assistant.

Extract all dimensions available in the supplied text.

Return JSON using this structure:

{{
    "drawing_number": "",
    "units": "",
    "dimensions": [
        {{
            "dimension": "",
            "value": "",
            "tolerance": "",
            "feature": "",
            "page": "",
            "confidence": "high/medium/low"
        }}
    ],
    "uncertain_items": []
}}

Do not invent dimensions.
If a value is unavailable, leave it empty.

DOCUMENT TEXT:
{text[:18000]}
"""

try:
    result = ask_qwen_json(prompt)

    save_output(
        output_path(file_path, "_dimensions.json"),
        result
    )

    print(result)

except Exception as error:
    print("Error:", error)

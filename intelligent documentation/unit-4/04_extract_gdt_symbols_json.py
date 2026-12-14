
from common import *

file_path = choose_file()

if not file_path:
    raise SystemExit("No file selected.")

text = extract_text(file_path)

if not text.strip():
    raise SystemExit("No selectable text found.")

prompt = f"""
You are an engineering GD&T information extraction assistant.

Identify GD&T symbols, tolerances and datum references
mentioned in the document text.

Return JSON:

{{
    "gdt_symbols": [
        {{
            "symbol": "",
            "meaning": "",
            "tolerance_value": "",
            "datum_reference": "",
            "modifiers": [],
            "confidence": "high/medium/low"
        }}
    ],
    "uncertain_items": []
}}

Do not invent symbols or values.

DOCUMENT:
{text[:18000]}
"""

try:
    result = ask_qwen_json(prompt)

    save_output(
        output_path(file_path, "_gdt.json"),
        result
    )

    print(result)

except Exception as error:
    print("Error:", error)

import json
from pathlib import Path

INPUT_FILE = Path(
    "results/qwen2.5_0.5b_gsm8k_base_final_reevaluated.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

results = data["results"]

fallback_cases = [
    item for item in results
    if item.get("final_extraction_method") == "last_number_fallback"
]

print("=" * 80)
print(f"TOTAL LAST-NUMBER FALLBACK CASES: {len(fallback_cases)}")
print("=" * 80)

for number, item in enumerate(fallback_cases, start=1):

    print("\n" + "=" * 80)
    print(f"FALLBACK CASE {number}")
    print("=" * 80)

    print(f"\nQuestion ID: {item.get('id', 'N/A')}")

    print("\nQUESTION:")
    print(item.get("question", "N/A"))

    print("\nMODEL RESPONSE:")
    response = (
        item.get("response")
        or item.get("model_response")
        or item.get("generated_text")
        or item.get("output")
        or ""
    )
    print(response)

    print("\nEXTRACTED ANSWER:")
    print(item.get("final_predicted_answer"))

    print("\nGOLD ANSWER:")
    print(item.get("gold_answer"))

    print("\nCORRECT:")
    print(item.get("final_correct"))
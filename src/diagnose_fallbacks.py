import json
import re
from pathlib import Path


INPUT_FILE = Path(
    "results/qwen2.5_0.5b_gsm8k_base_reevaluated.json"
)


def clean_number(value):
    if value is None:
        return None

    value = str(value).strip()
    value = value.replace(",", "")
    value = value.replace("$", "")
    value = value.replace("%", "")

    try:
        number = float(value)

        if number.is_integer():
            return str(int(number))

        return str(number)

    except ValueError:
        return value


def get_all_numbers(text):
    """
    Return all numerical values found in a model response.
    """

    if not text:
        return []

    numbers = re.findall(
        r"(?<![\w])\$?(-?\d[\d,]*(?:\.\d+)?)(?![\w])",
        text,
    )

    return [clean_number(number) for number in numbers]


def main():

    print("=" * 70)
    print("GSM8K FALLBACK EXTRACTION DIAGNOSTIC")
    print("=" * 70)

    if not INPUT_FILE.exists():
        print("\nERROR: Could not find:")
        print(INPUT_FILE.resolve())
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict) and "results" in data:
        results = data["results"]

    elif isinstance(data, list):
        results = data

    else:
        raise ValueError("Could not locate results in JSON file.")

    fallback_cases = [
        item
        for item in results
        if item.get("extraction_method") == "last_number_fallback"
    ]

    total_fallback = len(fallback_cases)

    selected_matches_gold = 0
    gold_appears_anywhere = 0
    suspicious_cases = []

    for index, item in enumerate(fallback_cases):

        gold = clean_number(item.get("gold_answer"))

        selected = clean_number(
            item.get("reevaluated_predicted_answer")
        )

        response = (
            item.get("response")
            or item.get("model_response")
            or item.get("generated_text")
            or item.get("output")
            or ""
        )

        numbers = get_all_numbers(response)

        if selected == gold:
            selected_matches_gold += 1

        if gold in numbers:
            gold_appears_anywhere += 1

        # Suspicious:
        # gold answer exists somewhere in response,
        # but fallback selected a different number.
        if gold in numbers and selected != gold:

            positions = [
                i for i, number in enumerate(numbers)
                if number == gold
            ]

            suspicious_cases.append(
                {
                    "question_id": item.get("id"),
                    "question": item.get("question"),
                    "gold_answer": gold,
                    "selected_answer": selected,
                    "gold_positions": positions,
                    "all_numbers": numbers,
                    "response": response,
                }
            )

    print(f"\nTotal fallback cases: {total_fallback}")

    if total_fallback:

        print(
            f"\nFallback selected gold answer: "
            f"{selected_matches_gold}/{total_fallback} "
            f"({selected_matches_gold / total_fallback * 100:.2f}%)"
        )

        print(
            f"Gold answer appears somewhere in response: "
            f"{gold_appears_anywhere}/{total_fallback} "
            f"({gold_appears_anywhere / total_fallback * 100:.2f}%)"
        )

    print(
        f"\nSuspicious cases "
        f"(gold appears, but fallback chose another number): "
        f"{len(suspicious_cases)}"
    )

    print("\n" + "=" * 70)
    print("SUSPICIOUS CASES")
    print("=" * 70)

    for case in suspicious_cases[:30]:

        print("\n" + "-" * 70)

        print(f"Question ID:     {case['question_id']}")
        print(f"Gold answer:     {case['gold_answer']}")
        print(f"Selected answer: {case['selected_answer']}")

        print(
            f"Gold positions:  "
            f"{case['gold_positions']}"
        )

        print(
            f"All numbers:     "
            f"{case['all_numbers'][-15:]}"
        )

        print("\nFINAL PART OF RESPONSE:")

        response = case["response"]

        # Only show the end so terminal output stays manageable
        print(response[-1000:])

    if len(suspicious_cases) > 30:

        print(
            f"\nOnly first 30 suspicious cases shown."
            f"\nTotal suspicious cases: {len(suspicious_cases)}"
        )

    # Save suspicious cases separately for later inspection
    output_file = Path(
        "results/gsm8k_fallback_diagnostic.json"
    )

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            {
                "total_fallback_cases": total_fallback,
                "fallback_selected_gold": selected_matches_gold,
                "gold_appears_anywhere": gold_appears_anywhere,
                "suspicious_count": len(suspicious_cases),
                "suspicious_cases": suspicious_cases,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 70)
    print("Diagnostic complete.")
    print(f"Saved to: {output_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()
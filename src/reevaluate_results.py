import json
import re
from pathlib import Path


# ---------------------------------------------------------
# File locations
# ---------------------------------------------------------
INPUT_FILE = Path("results/qwen2.5_0.5b_gsm8k_base.json")
OUTPUT_FILE = Path(
    "results/qwen2.5_0.5b_gsm8k_base_final_reevaluated.json"
)


def clean_number(value):
    """
    Normalize numerical answers before comparison.

    Examples:
        "1,250" -> "1250"
        "$36"    -> "36"
        "30.0"   -> "30"
    """

    if value is None:
        return None

    value = str(value).strip()

    value = value.replace(",", "")
    value = value.replace("$", "")
    value = value.replace("%", "")
    value = value.strip()

    try:
        number = float(value)

        if number.is_integer():
            return str(int(number))

        return str(number)

    except ValueError:
        return value


def find_numbers(text):
    """
    Find numerical values in a piece of text.
    """

    if not text:
        return []

    matches = re.findall(
        r"(?<![\w])\$?(-?\d[\d,]*(?:\.\d+)?)(?![\w])",
        text,
    )

    return [clean_number(value) for value in matches]


def extract_from_conclusion(response):
    """
    Search the final portion of the response for conclusion-style
    sentences before falling back to the last number anywhere.

    This does NOT use the gold answer.
    """

    if not response:
        return None

    # Work line-by-line first.
    lines = [
        line.strip()
        for line in response.splitlines()
        if line.strip()
    ]

    conclusion_starters = (
        "therefore",
        "thus",
        "so,",
        "so ",
        "hence",
        "in conclusion",
        "the final answer",
        "final answer",
        "the answer",
    )

    # Search from the END of the response backward.
    for line in reversed(lines):

        lower_line = line.lower()

        if lower_line.startswith(conclusion_starters):

            numbers = find_numbers(line)

            if numbers:
                # In a conclusion sentence, the first numerical
                # value is usually the answer being stated.
                return numbers[0]

    # -----------------------------------------------------
    # Sentence-level search
    # -----------------------------------------------------
    sentences = re.split(
        r"(?<=[.!?])\s+",
        response.strip(),
    )

    for sentence in reversed(sentences):

        lower_sentence = sentence.lower().strip()

        if any(
            marker in lower_sentence
            for marker in [
                "therefore",
                "thus",
                "hence",
                "final answer",
                "the answer is",
                "would need",
                "would have",
                "would cost",
                "would spend",
                "would save",
                "would earn",
                "will need",
                "will have",
                "will earn",
                "will cost",
                "is therefore",
                "is approximately",
                "is equal to",
            ]
        ):

            numbers = find_numbers(sentence)

            if numbers:
                return numbers[0]

    return None


def extract_answer(response):
    """
    Extract a numerical answer using the following priority:

    1. FINAL_ANSWER:
    2. \\boxed{...}
    3. Explicit answer phrases
    4. Conclusion sentence
    5. Last-number fallback
    """

    if not response:
        return None, "no_answer"

    # -----------------------------------------------------
    # 1. FINAL_ANSWER:
    # -----------------------------------------------------
    final_match = re.search(
        r'final[_\s]*answer\s*:\s*(.+)',
        response,
        re.IGNORECASE
    )

    if final_match:
        final_text = final_match.group(1).strip()

        # If the final answer contains an equation,
        # use the value after the LAST "=" sign.
        if "=" in final_text:
            final_text = final_text.split("=")[-1].strip()

        numbers = re.findall(
            r'-?\$?\d[\d,]*(?:\.\d+)?',
            final_text
        )

        if numbers:
            return clean_number(numbers[-1]), "final_answer_tag"

    # -----------------------------------------------------
    # 2. \boxed{...}
    # -----------------------------------------------------
    boxed_matches = re.findall(
        r"\\boxed\s*\{\s*(?:\\?\$)?\s*"
        r"(-?\d[\d,]*(?:\.\d+)?)\s*\}",
        response,
        flags=re.IGNORECASE,
    )

    if boxed_matches:
        return (
            clean_number(boxed_matches[-1]),
            "boxed_answer",
        )

    # -----------------------------------------------------
    # 3. Explicit answer phrases
    # -----------------------------------------------------
    explicit_patterns = [
        r"(?:the\s+)?final\s+(?:numerical\s+)?answer\s+is"
        r"\s*:?\s*(?:\\?\$)?\s*(-?\d[\d,]*(?:\.\d+)?)",

        r"(?:the\s+)?answer\s+is"
        r"\s*:?\s*(?:\\?\$)?\s*(-?\d[\d,]*(?:\.\d+)?)",

        r"answer\s*:\s*(?:\\?\$)?\s*"
        r"(-?\d[\d,]*(?:\.\d+)?)",
    ]

    for pattern in explicit_patterns:

        matches = re.findall(
            pattern,
            response,
            flags=re.IGNORECASE,
        )

        if matches:
            return (
                clean_number(matches[-1]),
                "explicit_answer_phrase",
            )

    # -----------------------------------------------------
    # 4. Conclusion sentence
    # -----------------------------------------------------
    conclusion_answer = extract_from_conclusion(response)

    if conclusion_answer is not None:
        return (
            clean_number(conclusion_answer),
            "conclusion_sentence",
        )

    # -----------------------------------------------------
    # 5. Last-number fallback
    # -----------------------------------------------------
    numbers = find_numbers(response)

    if numbers:
        return (
            clean_number(numbers[-1]),
            "last_number_fallback",
        )

    return None, "no_answer"


def main():

    if not INPUT_FILE.exists():

        print("ERROR: Could not find:")
        print(INPUT_FILE.resolve())

        return

    print("=" * 70)
    print("GSM8K FINAL BASELINE RE-EVALUATION")
    print("=" * 70)

    print("\nReading:")
    print(INPUT_FILE)

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):

        results = data

    elif isinstance(data, dict) and "results" in data:

        results = data["results"]

    else:

        raise ValueError(
            "Could not locate results in the JSON file."
        )

    total = len(results)

    original_correct = 0
    new_correct = 0

    changed_predictions = 0
    changed_correctness = 0

    method_counts = {
        "final_answer_tag": 0,
        "boxed_answer": 0,
        "explicit_answer_phrase": 0,
        "conclusion_sentence": 0,
        "last_number_fallback": 0,
        "no_answer": 0,
    }

    changed_cases = []

    # -----------------------------------------------------
    # Re-evaluate all stored responses
    # -----------------------------------------------------
    for index, item in enumerate(results):

        old_prediction = clean_number(
            item.get("predicted_answer")
        )

        gold_answer = clean_number(
            item.get("gold_answer")
        )

        old_correct = bool(
            item.get("correct", False)
        )

        response = (
            item.get("response")
            or item.get("model_response")
            or item.get("generated_text")
            or item.get("output")
            or ""
        )

        new_prediction, method = extract_answer(
            response
        )

        method_counts[method] += 1

        new_is_correct = (
            new_prediction is not None
            and gold_answer is not None
            and new_prediction == gold_answer
        )

        if old_correct:
            original_correct += 1

        if new_is_correct:
            new_correct += 1

        if old_prediction != new_prediction:
            changed_predictions += 1

        if old_correct != new_is_correct:

            changed_correctness += 1

            changed_cases.append(
                {
                    "index": index,
                    "question_id": item.get(
                        "id",
                        index,
                    ),
                    "question": item.get(
                        "question"
                    ),
                    "gold_answer": gold_answer,
                    "old_prediction": old_prediction,
                    "new_prediction": new_prediction,
                    "old_correct": old_correct,
                    "new_correct": new_is_correct,
                    "extraction_method": method,
                    "response": response,
                }
            )

        # Preserve original evaluation
        item["original_predicted_answer"] = (
            item.get("predicted_answer")
        )

        item["original_correct"] = (
            item.get("correct")
        )

        # Store final re-evaluation
        item["final_predicted_answer"] = (
            new_prediction
        )

        item["final_correct"] = (
            new_is_correct
        )

        item["final_extraction_method"] = (
            method
        )

    original_accuracy = (
        original_correct / total * 100
        if total
        else 0
    )

    new_accuracy = (
        new_correct / total * 100
        if total
        else 0
    )

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------
    summary = {
        "total_questions": total,
        "original_correct": original_correct,
        "original_accuracy": round(
            original_accuracy,
            4,
        ),
        "final_correct": new_correct,
        "final_accuracy": round(
            new_accuracy,
            4,
        ),
        "accuracy_change": round(
            new_accuracy - original_accuracy,
            4,
        ),
        "changed_predictions": changed_predictions,
        "changed_correctness": changed_correctness,
        "extraction_methods": method_counts,
        "changed_cases": changed_cases,
    }

    if isinstance(data, dict):

        data["final_reevaluation_summary"] = (
            summary
        )

        output_data = data

    else:

        output_data = {
            "final_reevaluation_summary": summary,
            "results": results,
        }

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------
    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            output_data,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # -----------------------------------------------------
    # Terminal report
    # -----------------------------------------------------
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    print(
        f"\nTotal questions:       {total}"
    )

    print("\nORIGINAL EVALUATION")

    print(
        f"Correct:               "
        f"{original_correct}"
    )

    print(
        f"Accuracy:              "
        f"{original_accuracy:.2f}%"
    )

    print("\nFINAL RE-EVALUATION")

    print(
        f"Correct:               "
        f"{new_correct}"
    )

    print(
        f"Accuracy:              "
        f"{new_accuracy:.2f}%"
    )

    print("\nCHANGE")

    print(
        f"Accuracy difference:   "
        f"{new_accuracy - original_accuracy:+.2f}%"
    )

    print(
        f"Changed predictions:   "
        f"{changed_predictions}"
    )

    print(
        f"Changed correct flags: "
        f"{changed_correctness}"
    )

    print("\nEXTRACTION METHODS")

    for method, count in method_counts.items():

        percentage = (
            count / total * 100
            if total
            else 0
        )

        print(
            f"{method:<27}"
            f"{count:>5} "
            f"({percentage:>6.2f}%)"
        )

    print("\nCORRECTNESS CHANGES")

    if not changed_cases:

        print(
            "No questions changed correctness."
        )

    else:

        for case in changed_cases[:30]:

            print("-" * 70)

            print(
                f"Question ID: "
                f"{case['question_id']}"
            )

            print(
                f"Gold:        "
                f"{case['gold_answer']}"
            )

            print(
                f"Old:         "
                f"{case['old_prediction']}"
            )

            print(
                f"New:         "
                f"{case['new_prediction']}"
            )

            print(
                f"Method:      "
                f"{case['extraction_method']}"
            )

            print(
                f"Correct:     "
                f"{case['old_correct']} -> "
                f"{case['new_correct']}"
            )

        if len(changed_cases) > 30:

            print(
                f"\nOnly first 30 shown. "
                f"All {len(changed_cases)} cases "
                f"are saved in the JSON."
            )

    print("\n" + "=" * 70)

    print(
        "Final re-evaluation complete."
    )

    print("\nSaved to:")
    print(OUTPUT_FILE)

    print("=" * 70)


if __name__ == "__main__":
    main()
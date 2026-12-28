"""Run retrieval locally. Add --answers to evaluate Gemini too."""

import argparse
import json
from pathlib import Path

from rag import UNKNOWN, answer, samples, search


def matches(reply, case):
    if not case["expected_source"]:
        return reply.strip() == UNKNOWN
    return all(k.lower() in reply.lower() for k in case["expected_keywords"])


def evaluate(with_answers=False):
    cases = json.loads(Path(__file__).with_name("questions.json").read_text())
    docs = samples()
    correct = total = passed = refused = 0
    for case in cases:
        question = case["question"]
        hits = search(docs, question)
        if case["expected_source"]:
            total += 1
            if case["expected_source"] in [name for name, _ in hits]:
                correct += 1
            else:
                print("Retrieval miss:", question)
        if with_answers:
            reply = answer(question, hits)
            if not matches(reply, case):
                print("Answer miss:", question, reply)
            elif case["expected_source"]:
                passed += 1
            else:
                refused += 1
    print(f"Source hit@3: {correct}/{total}")
    if with_answers:
        print(f"All keywords present: {passed}/{total}")
        print(f"Correct abstentions: {refused}/{len(cases) - total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true")
    evaluate(parser.parse_args().answers)

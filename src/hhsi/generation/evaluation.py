from collections import Counter
import re
import string


def normalize_answer(text):
    text = text.casefold().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(?:a|an|the)\b", " ", text).split())


def answer_metrics(prediction, reference):
    pred, gold = normalize_answer(prediction), normalize_answer(reference)
    exact = int(pred == gold)
    pt, gt = pred.split(), gold.split()
    if not pt or not gt:
        return {"exact_match": exact, "token_f1": float(exact)}
    matched = sum((Counter(pt) & Counter(gt)).values())
    return {"exact_match": exact, "token_f1": 2 * matched / (len(pt) + len(gt))}


def evaluate_roster(predictions, references, roster):
    roster = tuple(roster)
    if len(roster) != len(set(roster)) or set(predictions) != set(roster):
        raise ValueError("Predictions must match the declared roster exactly")
    if any(qid not in references or not references[qid].strip() for qid in roster):
        raise ValueError("Missing reference on the declared roster")
    return {qid: answer_metrics(predictions[qid], references[qid]) for qid in roster}

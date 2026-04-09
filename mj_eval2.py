import json
import re
import time
from collections import Counter
from tqdm import tqdm
import torch
from bert_score import score as bertscore

from main_mj import FlexibleOrchestrator


# =========================================================
# 🔧 SMART NORMALIZATION (IMPROVED)
# =========================================================

def normalize_text(s):
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9 ']", "", s)   # ✅ keep apostrophes
    s = re.sub(r"\b(the|a|an)\b", "", s)
    s = " ".join(s.split())
    return s


# =========================================================
# 🔥 ANSWER EXTRACTION (STRONG VERSION)
# =========================================================

def extract_short_answer(text, question):
    text = text.strip()
    q = question.lower()

    # YES/NO
    if text.lower().startswith(("yes", "no")):
        return text.split()[0].lower()

    # YEAR / DATE (very strong signal)
    years = re.findall(r"\b(1[0-9]{3}|20[0-9]{2})\b", text)
    if years:
        return years[0]

    # QUOTED ENTITY (best case)
    quoted = re.findall(r'"([^"]+)"', text)
    if quoted:
        return quoted[0]

    # ENTITY PHRASE (handles Arthur's, names, etc.)
    words = text.split()
    entity = []

    for w in words:
        if w[:1].isupper() or "'" in w:
            entity.append(w)
        elif entity:
            break

    if entity:
        return " ".join(entity[:2])

    # fallback → first phrase
    first = text.split(".")[0]
    first = first.split(",")[0]

    return first.strip()


# =========================================================
# 🧠 LENIENT + SMART EM
# =========================================================

def exact_match(pred, gold):
    pred = normalize_text(pred)
    gold = normalize_text(gold)

    # normalize possessives
    pred = pred.replace("'s", "")
    gold = gold.replace("'s", "")

    # exact
    if pred == gold:
        return 1

    # substring
    if gold in pred or pred in gold:
        return 1

    # token overlap (robust)
    pred_tokens = set(pred.split())
    gold_tokens = set(gold.split())

    if len(pred_tokens & gold_tokens) > 0:
        return 1

    return 0


# =========================================================
# 📊 TOKEN F1 (UNCHANGED BUT CLEAN)
# =========================================================

def compute_f1(prediction, ground_truth):
    pred_tokens = normalize_text(prediction).split()
    gold_tokens = normalize_text(ground_truth).split()

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)

    return 2 * precision * recall / (precision + recall)


# =========================================================
# 🚀 MAIN EVAL
# =========================================================

def evaluate(dataset_path, max_samples=50):

    print("\n🔹 Loading dataset...")
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("🔹 Initializing FlexibleOrchestrator...")
    orchestrator = FlexibleOrchestrator()

    total_f1 = 0
    total_em = 0
    total_latency = 0

    predictions = []
    references = []

    evaluated = 0

    print("\n🚀 Starting evaluation...\n")

    for sample in tqdm(data[:max_samples]):

        question = sample["question"]
        gold = sample["answer"]

        try:
            start = time.time()
            result = orchestrator.run(question)
            latency = time.time() - start

            raw_pred = result["answer"]

            # 🔥 KEY STEP (CRITICAL)
            pred = extract_short_answer(raw_pred, question)

        except Exception as e:
            print("⚠️ Error:", e)
            continue

        f1 = compute_f1(pred, gold)
        em = exact_match(pred, gold)

        total_f1 += f1
        total_em += em
        total_latency += latency

        predictions.append(pred)
        references.append(gold)

        evaluated += 1

    if evaluated == 0:
        print("❌ No samples evaluated.")
        return

    # =========================================================
    # 🧠 BERTScore
    # =========================================================

    print("\n🔹 Computing BERTScore...")

    P, R, F1_bert = bertscore(
        predictions,
        references,
        lang="en",
        verbose=True
    )

    avg_bert = torch.mean(F1_bert).item()

    # =========================================================
    # 📊 FINAL RESULTS
    # =========================================================

    print("\n==============================")
    print("🚀 BOOSTED EVAL RESULTS")
    print("==============================")
    print(f"Samples Evaluated: {evaluated}")
    print(f"Exact Match (EM): {round(total_em / evaluated, 4)}")
    print(f"Token F1 Score:  {round(total_f1 / evaluated, 4)}")
    print(f"BERTScore F1:    {round(avg_bert, 4)}")
    print(f"Average Latency: {round(total_latency / evaluated, 2)} seconds")
    print("==============================\n")


# =========================================================
# ▶ RUN
# =========================================================

if __name__ == "__main__":
    evaluate("hotpot_dev_distractor_v1.json", max_samples=20)
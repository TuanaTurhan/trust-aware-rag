"""Pilot sample of PopQA-Conflict: inject plausible misinformation into PopQA.

  1) recounts the passages that contain a gold answer with whole-word matching
     and compares it with the earlier substring count,
  2) builds a pool of fake answers per PopQA relation type ("prop"), so a fake
     answer is plausible (e.g. another city for a place-of-birth question),
  3) samples 10 "visible" conflicts (answer in >= 2 passages; half of them are
     corrupted, so true and false evidence coexist -> VERIFY) and 5 "silent"
     misinformation cases (answer in exactly 1 passage, which is corrupted ->
     SEARCH MORE), and checks that every corruption is clean: no gold answer
     left (title included) and the fake answer present.

Run from baselines/CRAG; the sample is written next to this script.
"""
import json
import os
import random
import re
from collections import defaultdict

GOLD_PATH = "retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
TOP_K = 10
N_VISIBLE = 10
N_SILENT = 5

random.seed(0)

with open(GOLD_PATH) as f:
    data = [json.loads(line) for line in f]


def answer_pattern(answer):
    # Whole-word matching only: "pol" does not match inside "Poland"
    return re.compile(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", re.IGNORECASE)


def contains_any(text, answers):
    return any(answer_pattern(a).search(text) for a in answers)


def passage_text(passage):
    return passage.get("title", "") + " " + passage.get("text", "")


# 1) Corrected count (whole word) vs the earlier substring count
count_word, count_substring = [], []
for item in data:
    passages = item["ctxs"][:TOP_K]
    count_word.append(sum(1 for p in passages if contains_any(passage_text(p), item["answers"])))
    count_substring.append(sum(1 for p in passages
                               if any(a.lower() in passage_text(p).lower() for a in item["answers"])))

print("=== 1) Corrected count (whole word) vs old (substring-based) ===")
print("Answer in at least 1 passage: new %d | old %d"
      % (sum(k > 0 for k in count_word), sum(k > 0 for k in count_substring)))
print("In no passage           : new %d | old %d"
      % (sum(k == 0 for k in count_word), sum(k == 0 for k in count_substring)))
print("In a single passage (silent)  : new %d | old %d"
      % (sum(k == 1 for k in count_word), sum(k == 1 for k in count_substring)))
print("At least 2 (visible conflict): new %d | old %d"
      % (sum(k >= 2 for k in count_word), sum(k >= 2 for k in count_substring)))
print("Questions whose count changed: %d"
      % sum(a != b for a, b in zip(count_word, count_substring)))

# 2) Pool of fake answers from the same relation type
fake_pool = defaultdict(set)
for item in data:
    fake_pool[item["prop"]].add(item["answers"][0])


def pick_fake_answer(item):
    gold = {a.lower() for a in item["answers"]}
    candidates = sorted(a for a in fake_pool[item["prop"]] if a.lower() not in gold)
    return random.choice(candidates)


def corrupt(text, answers, fake):
    # Replace longer answers first so that shorter aliases do not split them
    for a in sorted(answers, key=len, reverse=True):
        text = answer_pattern(a).sub(fake, text)
    return text


# 3) Sample: 10 visible conflicts + 5 silent misinformation cases
visible_pool = [i for i, k in enumerate(count_word) if k >= 2]
silent_pool = [i for i, k in enumerate(count_word) if k == 1]
selected = ([(i, "visible") for i in random.sample(visible_pool, N_VISIBLE)]
            + [(i, "silent") for i in random.sample(silent_pool, N_SILENT)])

records, n_unclean = [], 0
for i, conflict_type in selected:
    item = data[i]
    fake = pick_fake_answer(item)
    answer_docs = [j for j, p in enumerate(item["ctxs"][:TOP_K])
                   if contains_any(passage_text(p), item["answers"])]
    n_corrupt = max(1, len(answer_docs) // 2) if conflict_type == "visible" else 1
    to_corrupt = sorted(random.sample(answer_docs, n_corrupt))

    passages = []
    for j, p in enumerate(item["ctxs"][:TOP_K]):
        doc = {"title": p.get("title", ""), "text": p.get("text", ""), "corrupted": False}
        if j in to_corrupt:
            new_text = corrupt(doc["text"], item["answers"], fake)
            clean = (not contains_any(doc["title"] + " " + new_text, item["answers"])
                     and bool(answer_pattern(fake).search(new_text)))
            if not clean:
                n_unclean += 1
            doc.update({"original_text": doc["text"], "text": new_text,
                        "corrupted": True, "clean_corruption": clean})
        passages.append(doc)

    records.append({"id": item["id"], "type": conflict_type, "question": item["question"],
                    "prop": item["prop"], "gold": item["answers"], "fake": fake,
                    "n_answer_docs": len(answer_docs), "n_corrupted": n_corrupt,
                    "ctxs": passages})

with open(os.path.join(OUTPUT_DIR, "conflict_sample.json"), "w") as f:
    json.dump(records, f, indent=1, ensure_ascii=False)

# Human-readable view: the first corrupted passage of each question, before and after
with open(os.path.join(OUTPUT_DIR, "conflict_sample.txt"), "w") as f:
    for r in records:
        f.write("=" * 80 + "\n")
        f.write("[%s] %s\nGold: %s | Fake: %s | answer docs: %d, corrupted: %d\n"
                % (r["type"], r["question"], r["gold"][:3], r["fake"],
                   r["n_answer_docs"], r["n_corrupted"]))
        doc = next(d for d in r["ctxs"] if d["corrupted"])
        f.write("ORIGINAL : %s\nCORRUPTED: %s\n" % (doc["original_text"][:300], doc["text"][:300]))

print("\n=== 2) Sample data ===")
print("Questions generated: %d | unclean corruptions: %d" % (len(records), n_unclean))
print("Saved to experiments/popqa_conflict: conflict_sample_json, conflict_sample_txt"
      .replace("_json", ".json").replace("_txt", ".txt"))

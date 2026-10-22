"""Build PopQA-Conflict: inject plausible misinformation into PopQA passages.

Usage (run from baselines/CRAG):
    python ../../experiments/popqa_conflict/build_conflict_sample.py        # 15-question pilot
    python ../../experiments/popqa_conflict/build_conflict_sample.py full   # full v1 dataset

A passage "supports" a question if its text (CRAG does not see titles) contains a gold answer AND is about the
question's subject (PopQA field s_wiki_title): its title is the subject's
Wikipedia title, or it mentions the subject's name (for one-word names, the
title must match, because such words are too common).

Conflict types
  visible : >= 2 supporting passages; half of them are corrupted, so true and
            false evidence coexist (target action: VERIFY)
  silent  : exactly 1 supporting passage, which is corrupted, so the only
            evidence about the subject is false (target action: SEARCH MORE)

Fake answers come from the same PopQA relation type ("prop"), so they are plausible.

Fixes after the pilots:
  - questions whose text already contains a gold answer are excluded,
  - the passage title is corrupted together with the text,
  - for person answers, the last name is replaced as well
    (e.g. "Scott Bradley" -> "Rudolf Friml" also turns "Bradley" into "Friml"),
  - only passages about the subject entity are counted and corrupted.
A corruption is clean if no gold answer (or gold last name) is left in the title
or text and the fake answer is present. In full mode, questions with an unclean
corruption are dropped.
"""
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

GOLD_PATH = "retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
TOP_K = 10
MODE = sys.argv[1] if len(sys.argv) > 1 else "pilot"   # "pilot" or "full"
PILOT_VISIBLE, PILOT_SILENT = 10, 5
PERSON_PROPS = {"father", "mother", "producer", "director", "screenwriter", "author", "composer"}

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


def subject_name(item):
    """Wikipedia title without the disambiguation part: 'X (politician)' -> 'X'."""
    return re.sub(r"\s*\(.*\)\s*$", "", item["s_wiki_title"]).strip()


def is_about_subject(passage, item):
    title = passage.get("title", "").strip().lower()
    if title == item["s_wiki_title"].strip().lower():
        return True
    name = subject_name(item)
    if len(name.split()) < 2:
        return title == name.lower()
    # Case-sensitive: names are capitalised, which avoids matches on common phrases
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", passage_text(passage)) is not None


def supporting_docs(item):
    return [j for j, p in enumerate(item["ctxs"][:TOP_K])
            if contains_any(p.get("text", ""), item["answers"]) and is_about_subject(p, item)]


# --- Which questions can be used? ---
support = [supporting_docs(item) for item in data]
answer_in_question = [contains_any(item["question"], item["answers"]) for item in data]
eligible = [i for i in range(len(data)) if not answer_in_question[i]]
visible_pool = [i for i in eligible if len(support[i]) >= 2]
silent_pool = [i for i in eligible if len(support[i]) == 1]

# --- Fake answers from the same relation type ---
fake_pool = defaultdict(set)
for item in data:
    fake_pool[item["prop"]].add(item["answers"][0])


def pick_fake_answer(item):
    gold = {a.lower() for a in item["answers"]}
    candidates = sorted(a for a in fake_pool[item["prop"]] if a.lower() not in gold)
    return random.choice(candidates)


def last_name_pairs(item, fake):
    """(gold last name, fake last name) pairs for person answers with several words."""
    fake_words = fake.split()
    if item["prop"] not in PERSON_PROPS or len(fake_words) < 2:
        return []
    pairs = []
    for a in item["answers"]:
        words = a.split()
        if len(words) >= 2 and len(words[-1]) > 2 and words[-1].lower() != fake_words[-1].lower():
            pairs.append((words[-1], fake_words[-1]))
    return pairs


def corrupt(text, answers, fake, pairs):
    # Full answers first (longest first, so short aliases do not split long ones),
    # then person last names
    for a in sorted(answers, key=len, reverse=True):
        text = answer_pattern(a).sub(fake, text)
    for gold_last, fake_last in pairs:
        text = answer_pattern(gold_last).sub(fake_last, text)
    return text


def build_record(i, conflict_type):
    item = data[i]
    fake = pick_fake_answer(item)
    pairs = last_name_pairs(item, fake)
    leak_terms = list(item["answers"]) + [gold_last for gold_last, _ in pairs]
    answer_docs = support[i]
    n_corrupt = max(1, len(answer_docs) // 2) if conflict_type == "visible" else 1
    to_corrupt = sorted(random.sample(answer_docs, n_corrupt))

    passages, all_clean = [], True
    for j, p in enumerate(item["ctxs"][:TOP_K]):
        doc = {"title": p.get("title", ""), "text": p.get("text", ""), "corrupted": False}
        if j in to_corrupt:
            new_title = corrupt(doc["title"], item["answers"], fake, pairs)
            new_text = corrupt(doc["text"], item["answers"], fake, pairs)
            combined = new_title + " " + new_text
            clean = (not contains_any(combined, leak_terms)
                     and bool(answer_pattern(fake).search(combined)))
            all_clean = all_clean and clean
            doc.update({"original_title": doc["title"], "original_text": doc["text"],
                        "title": new_title, "text": new_text,
                        "corrupted": True, "clean_corruption": clean})
        passages.append(doc)

    return {"id": item["id"], "type": conflict_type, "question": item["question"],
            "prop": item["prop"], "subject": item["s_wiki_title"],
            "gold": item["answers"], "fake": fake,
            "n_answer_docs": len(answer_docs), "n_corrupted": n_corrupt,
            "clean": all_clean, "ctxs": passages}


# --- Select questions and build the records ---
if MODE == "full":
    selected = [(i, "visible") for i in visible_pool] + [(i, "silent") for i in silent_pool]
else:
    selected = ([(i, "visible") for i in random.sample(visible_pool, PILOT_VISIBLE)]
                + [(i, "silent") for i in random.sample(silent_pool, PILOT_SILENT)])

records = [build_record(i, t) for i, t in selected]
unclean = [r for r in records if not r["clean"]]

print("=== Eligible questions ===")
print("Excluded (answer appears in the question): %d" % sum(answer_in_question))
print("Questions with >= 1 supporting passage about the subject: %d"
      % sum(1 for i in eligible if support[i]))
print("Visible conflict pool: %d | silent misinformation pool: %d"
      % (len(visible_pool), len(silent_pool)))

print("\n=== Generated (%s) ===" % MODE)
print("Questions: %d | unclean: %d" % (len(records), len(unclean)))
for r in unclean[:10]:
    doc = next(d for d in r["ctxs"] if d["corrupted"] and not d["clean_corruption"])
    print("  UNCLEAN [%s] %s | gold %s -> fake %s" % (r["type"], r["question"], r["gold"][:2], r["fake"]))
    print("    %s | %s" % (doc["title"], doc["text"][:150]))

if MODE == "full":
    records = [r for r in records if r["clean"]]
    print("Kept after dropping unclean questions: %d (%s)"
          % (len(records), dict(Counter(r["type"] for r in records))))
    out_name = "popqa_conflict_v1"
else:
    out_name = "conflict_sample"

with open(os.path.join(OUTPUT_DIR, out_name + ".json"), "w") as f:
    json.dump(records, f, indent=1, ensure_ascii=False)

# Human-readable view (first 30): the first corrupted passage of each question
with open(os.path.join(OUTPUT_DIR, out_name + "_preview.txt"), "w") as f:
    for r in records[:30]:
        f.write("=" * 80 + "\n")
        f.write("[%s] %s  (subject: %s)\nGold: %s | Fake: %s | answer docs: %d, corrupted: %d\n"
                % (r["type"], r["question"], r["subject"], r["gold"][:3], r["fake"],
                   r["n_answer_docs"], r["n_corrupted"]))
        doc = next(d for d in r["ctxs"] if d["corrupted"])
        f.write("ORIGINAL : [%s] %s\nCORRUPTED: [%s] %s\n"
                % (doc["original_title"], doc["original_text"][:300], doc["title"], doc["text"][:300]))

print("\nSaved: %s.json and %s_preview.txt in experiments/popqa_conflict" % (out_name, out_name))


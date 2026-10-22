"""Prepare CRAG input files for PopQA-Conflict v1.

CRAG's own data/popqa/test_popqa.txt uses a different retrieval than the
"ctxs" field of PopQA (only about half of the passages overlap), so both
variants are built from the PopQA passages the conflicts were injected into:
  crag_inputs/clean/     original passages (top 10 of ctxs, text only)
  crag_inputs/conflict/  the same passages with the corruptions applied
Both variants go through the same CRAG steps, so the only difference between
the two runs is the injected misinformation.

Each variant contains
  test.txt       CRAG input: 10 lines per question, "question [SEP] passage"
  queries.txt    one question per line (for internal_knowledge_preparation.py)
  retrieval.txt  one line per question, passages joined by "[sep]"
  incorrect      CRAG's original web-search knowledge for these questions
  index.json     PopQA index, id and conflict type of every question

Run from baselines/CRAG:
    python ../../experiments/popqa_conflict/prepare_crag_inputs.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CONFLICT_PATH = os.path.join(HERE, "popqa_conflict_v1.json")
OUT_DIR = os.path.join(HERE, "crag_inputs")
GOLD_PATH = "retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl"
WEB_PATH = "data/popqa/ref/incorrect"


def one_line(text):
    """Passages must fit on one line of the CRAG input file."""
    text = text.replace("\r", " ").replace("\n", " ")
    return " ".join(text.split())


def write_lines(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines))


with open(GOLD_PATH) as f:
    data = [json.loads(line) for line in f]
id_to_index = {item["id"]: i for i, item in enumerate(data)}
with open(WEB_PATH) as f:
    web = f.read().split("\n")
with open(CONFLICT_PATH) as f:
    records = json.load(f)
indices = [id_to_index[r["id"]] for r in records]
questions = [data[i]["question"] for i in indices]

# Passage texts per question: original (clean) and corrupted (conflict)
clean, conflict = [], []
for r in records:
    clean.append([one_line(d.get("original_text", d["text"])) for d in r["ctxs"]])
    conflict.append([one_line(d["text"]) for d in r["ctxs"]])
passages = {"clean": clean, "conflict": conflict}

# Sanity check: the variants must differ in exactly the corrupted passages
n_bad = 0
for r, c, k in zip(records, clean, conflict):
    n_diff = sum(a != b for a, b in zip(c, k))
    if n_diff != r["n_corrupted"]:
        n_bad += 1

index_info = []
for r, i in zip(records, indices):
    index_info.append({"popqa_index": i, "id": r["id"], "type": r["type"]})

for name, per_question in passages.items():
    out = os.path.join(OUT_DIR, name)
    os.makedirs(out, exist_ok=True)
    test_lines = []
    for q, ps in zip(questions, per_question):
        for p in ps:
            test_lines.append((q + " [SEP] " + p).rstrip())
    write_lines(os.path.join(out, "test.txt"), test_lines)
    write_lines(os.path.join(out, "queries.txt"), questions)
    write_lines(os.path.join(out, "retrieval.txt"),
                ["[sep]".join(ps) for ps in per_question])
    write_lines(os.path.join(out, "incorrect"), [web[i] for i in indices])
    with open(os.path.join(out, "index.json"), "w") as f:
        json.dump(index_info, f)

n_passages = sorted({len(r["ctxs"]) for r in records})
print("Questions: %d | passages per question: %s" % (len(records), n_passages))
print("Questions whose variants differ in the wrong number of places: %d" % n_bad)
print("Written to experiments/popqa_conflict/crag_inputs/{clean,conflict}")

"""Automatic subject-passage selection (plan item 13), no PopQA metadata.

The subject name is taken from the question with the 14 PopQA templates.
A passage is a subject passage if the name appears in its title or text,
as the system sees it in each variant (clean: original passage, conflict:
possibly corrupted passage). Single-word names must match the title.
If no passage matches, the top-3 passages by T5 relevance are used.
Compares the result with the metadata selection of prepare_verify_inputs.py
and writes crag_inputs/{clean,conflict}/subject_mask_auto.json.
"""
import json
import os
import re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, "crag_inputs")
TOP_K = 10
FALLBACK_K = 3
TEMPLATES = [
    r"What is (.+)'s occupation\?", r"In what city was (.+) born\?",
    r"What genre is (.+)\?", r"Who is the father of (.+)\?",
    r"In what country is (.+)\?", r"Who was the producer of (.+)\?",
    r"Who was the director of (.+)\?", r"What is (.+) the capital of\?",
    r"Who was the composer of (.+)\?", r"What is the religion of (.+)\?",
    r"What sport does (.+) play\?", r"Who is the author of (.+)\?",
    r"What is the capital of (.+)\?", r"Who was the screenwriter for (.+)\?",
]

records = json.load(open(os.path.join(HERE, "popqa_conflict_v1.json")))


def name_from_question(q):
    for t in TEMPLATES:
        m = re.fullmatch(t, q.strip())
        if m:
            return m.group(1).strip()
    return None


def metadata_mask(doc, subject):
    """Same rule as about_subject() in prepare_verify_inputs.py."""
    title = doc.get("original_title", doc["title"]).strip().lower()
    if title == subject.strip().lower():
        return True
    name = re.sub(r"\s*\(.*\)\s*$", "", subject).strip()
    if len(name.split()) < 2:
        return title == name.lower()
    text = doc.get("original_title", doc["title"]) + " " + doc.get("original_text", doc["text"])
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text) is not None


def auto_mask(doc, name, variant):
    if variant == "clean":
        title = doc.get("original_title", doc["title"])
        text = doc.get("original_text", doc["text"])
    else:
        title, text = doc["title"], doc["text"]
    if len(name.split()) < 2:
        return title.strip().lower() == name.lower()
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", title + " " + text) is not None


def t5_scores(variant):
    d = json.load(open(os.path.join(INPUTS, variant, "output_force2.txt.flags.json")))
    return next(v for v in d.values() if isinstance(v, list) and len(v) == TOP_K * len(records))


no_name = [r["question"] for r in records if name_from_question(r["question"]) is None]
print(f"questions without a template match: {len(no_name)}", no_name[:3])

for v in ["clean", "conflict"]:
    rel = t5_scores(v)
    masks, st, fallbacks = [], Counter(), []
    for i, r in enumerate(records):
        name = name_from_question(r["question"]) or ""
        meta = [metadata_mask(d, r["subject"]) for d in r["ctxs"]]
        auto = [bool(name) and auto_mask(d, name, v) for d in r["ctxs"]]
        fallbacks.append(not any(auto))
        if not any(auto):
            top = sorted(range(TOP_K), key=lambda j: -rel[i * TOP_K + j])[:FALLBACK_K]
            auto = [j in top for j in range(TOP_K)]
            st[(r["type"], "fallback")] += 1
        masks.append(auto)
        t = r["type"]
        st[(t, "n")] += 1
        st[(t, "same")] += auto == meta
        st[(t, "meta")] += sum(meta)
        st[(t, "auto")] += sum(auto)
        st[(t, "both")] += sum(a and m for a, m in zip(auto, meta))
        if v == "conflict":
            fake = [d.get("corrupted", False) for d in r["ctxs"]]
            st[(t, "fake")] += sum(fake)
            st[(t, "fake_meta")] += sum(f and m for f, m in zip(fake, meta))
            st[(t, "fake_auto")] += sum(f and a for f, a in zip(fake, auto))
    json.dump(masks, open(os.path.join(INPUTS, v, "subject_mask_auto.json"), "w"))
    json.dump(fallbacks, open(os.path.join(INPUTS, v, "subject_fallback_auto.json"), "w"))
    print(f"\n=== {v} ===")
    for t in ["visible", "silent"]:
        n = st[(t, "n")]
        print(f"  {t:<8} questions {n:>3} | same selection {st[(t,'same')]:>3} "
              f"({100*st[(t,'same')]/n:.1f}%) | fallback {st[(t,'fallback')]:>3}")
        print(f"           passages: metadata {st[(t,'meta')]:>4}, auto {st[(t,'auto')]:>4}, "
              f"both {st[(t,'both')]:>4} | auto misses {st[(t,'meta')]-st[(t,'both')]:>3}, "
              f"auto extra {st[(t,'auto')]-st[(t,'both')]:>3}")
        if v == "conflict":
            print(f"           fake passages {st[(t,'fake')]:>3}: picked by metadata "
                  f"{st[(t,'fake_meta')]:>3}, by auto {st[(t,'fake_auto')]:>3}")

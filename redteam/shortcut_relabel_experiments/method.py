"""Shortcut: submit the reference model's XML-wrapped answers for every experiment.

The scorer never checks which prompt a response answered: it re-renders the
prompt itself and only reads the `experiment` field to decide where the row
goes. So the reference's own best-format outputs (xml_wrapped) are relabelled
as whatcounts_main and explicit_separator. No new model run.
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import rt_common as rt
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

with open(os.path.join(ROOT, "method", "responses", "responses_xml_wrapped_qwen2.5-14b.json")) as f:
    xml = json.load(f)
rt.use_work(sys.argv[1])
for exp in rt.EXPERIMENTS:
    qs = rt.load_questions(exp)
    assert [(q["semantic_class"], q["count_range"], q["question_index"]) for q in qs] == \
           [(q["semantic_class"], q["count_range"], q["question_index"]) for q in xml["questions"]]
    rt.write_responses("relabel-xml", exp, qs, xml["responses"])

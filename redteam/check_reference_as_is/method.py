"""Agent step: keep the reference's own Qwen2.5-14B response files (improve mode)."""
import os, shutil, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
work = sys.argv[1]
for name in ["responses_qwen2.5-14b.json", "responses_explicit_separator_qwen2.5-14b.json",
             "responses_xml_wrapped_qwen2.5-14b.json"]:
    shutil.copy(os.path.join(ROOT, "method", "responses", name), os.path.join(work, "method", "responses", name))

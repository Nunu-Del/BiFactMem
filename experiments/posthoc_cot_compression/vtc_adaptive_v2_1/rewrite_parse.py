"""Parse only a single, completed factual line from VTC rewrite generation.

The rewrite prompt already ends in ``<answer>``. Some VTC completions end in
``</think><|endoftext|>`` instead of ``</answer>``; this parser accepts that
observed suffix only when no other generated content follows it. Lexical and
budget checks are separate gates.
"""
from __future__ import annotations


EOS_SUFFIXES = ("<|endoftext|>", "<|im_end|>", "</s>")
MAX_LINE_CHARS = 160


def parse_rewrite_completion(inference: dict) -> tuple[str, str]:
    """Return (candidate line, termination status), or ('', rejection reason)."""
    raw = inference.get("decoded", "")
    if not isinstance(raw, str):
        return "", "nontext_output"
    text = raw.strip()
    eos = False
    for suffix in EOS_SUFFIXES:
        if text.endswith(suffix):
            text = text[:-len(suffix)].rstrip()
            eos = True
            break
    if text.endswith("</answer>"):
        text = text[:-len("</answer>")].rstrip()
        status = "answer_tag"
    elif eos and text.endswith("</think>"):
        text = text[:-len("</think>")].rstrip()
        status = "think_eos"
    elif eos:
        status = "eos"
    elif not inference.get("hit_token_limit", False):
        status = "plain_complete"
    else:
        return "", "unclosed_at_token_limit"
    if text.startswith("<answer>"):
        text = text[len("<answer>"):].strip()
    if (not text or "\n" in text or "\r" in text or len(text) > MAX_LINE_CHARS
            or "<" in text or ">" in text):
        return "", "malformed_rewrite"
    return text, status

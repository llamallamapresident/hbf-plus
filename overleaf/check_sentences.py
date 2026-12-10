"""List sentences in the report's prose longer than a word limit."""

import glob
import re
import sys

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 32
for path in sorted(glob.glob("sections/*.tex")):
    text = open(path, encoding="utf-8").read()
    text = re.sub(
        r"\\begin\{(table\*?|figure\*?|tabularx|tabular)\}.*?\\end\{\1\}",
        " ",
        text,
        flags=re.S,
    )
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?", " ", text)
    for sentence in re.split(r"(?<=[.?!])\s+", " ".join(text.split())):
        words = sentence.split()
        if len(words) > LIMIT:
            print(f"{path} ({len(words)} words): {sentence[:160]}")

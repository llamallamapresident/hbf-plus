"""Flag colons, semicolons and em dashes in the report's prose (not in commands)."""

import glob
import re
import sys

COMMANDS = re.compile(
    r"\\(ref|label|cite|input|includegraphics|begin|end|url|href|resizebox)\{[^}]*\}"
)
OPTIONS = re.compile(r"\[[^\]]*\]")
MARKS = ((";", "semicolon"), ("---", "em dash"), ("\u2014", "em dash"), (":", "colon"))

problems = 0
for path in sorted(glob.glob("sections/*.tex")) + ["main.tex"]:
    for number, line in enumerate(open(path, encoding="utf-8"), 1):
        text = COMMANDS.sub("", line.split("%")[0] if "\\%" not in line else line)
        text = OPTIONS.sub("", text)
        for mark, name in MARKS:
            if mark in text:
                problems += 1
                print(f"{path}:{number} {name}: {line.strip()[:110]}")
sys.exit(1 if problems else 0)

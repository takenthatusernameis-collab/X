from pathlib import Path

p = Path.cwd() / "state" / "LEARNING_STATE.md"
lines = p.read_text().splitlines()
for n in (60, 61, 62, 63):
    print(n, repr(lines[n - 1][-80:]))
# slice_source.py — run once. Idempotent: always slices from raw file.
with open("data/Benjamin_Franklin_2.txt", encoding="utf-8") as f:
    lines = f.readlines()

start = 544        # 0-indexed: line 545 = "Dear son..."
end = 8212         # 0-indexed: line 8213 = END marker, so stop before it

with open("data/Benjamin_Franklin.txt", "w", encoding="utf-8") as f:
    f.writelines(lines[start:end])

print(f"Kept lines {start+1}–{end} ({end-start} lines)")
print(f"First line: {lines[start].strip()[:120]}")
print(f"Last line:  {lines[end-1].strip()[:120]}")
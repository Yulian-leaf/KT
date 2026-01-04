from pathlib import Path

IN_PATH = Path("/data/YCH/related_data/student_max200sequence_5groups.txt")
OUT_FIRST = Path("/data/YCH/related_data/first_row.txt")
OUT_OTHER = Path("/data/YCH/related_data/other_rows.txt")
OUT_TOTAL = Path("/data/YCH/related_data/total.txt")
def strip_last2(s: str) -> str:
    return s[:-2] if len(s) >= 2 else ""

# Step 1: 读取所有行
lines = IN_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
print(f"[1] 原始行数：{len(lines)}")

# Step 2: 对每行进行字段分割 + 去掉后2个字符
processed_lines = []
for idx, line in enumerate(lines, start=1):
    fields = [f.strip() for f in line.split(",") if f.strip()]
    new_fields = [strip_last2(f) for f in fields]
    processed_line = ",".join(new_fields)
    processed_lines.append(processed_line)
    print(f"    第{idx}行：原始 {len(fields)} 个字段 → 处理后前5个示例：{new_fields[:5]}")

# Step 3: 保存第1行
OUT_FIRST.write_text(processed_lines[0] + "\n", encoding="utf-8")
print(f"[2] 第一行写入 {OUT_FIRST}")

# Step 4: 保存其余行
with OUT_OTHER.open("w", encoding="utf-8") as f:
    for idx, pline in enumerate(processed_lines[1:], start=2):
        f.write(pline + "\n")
        print(f"    写入第{idx}行到 other_rows.txt")
print(f"[3] 剩余 {len(processed_lines)-1} 行写入 {OUT_OTHER}")

with OUT_TOTAL.open("w", encoding="utf-8") as f:
    for idx, pline in enumerate(processed_lines[0:], start=1):
        f.write(pline + "\n")
        print(f"    写入第{idx}行到 total_rows.txt")
"""一次性修复 p5_scale.py 里 5 处内嵌 ASCII 双引号（改用「」）"""
import sys

p = r"C:\Users\luojie\projects\fly-reasoning\src\build\p5_scale.py"
s = open(p, encoding="utf-8").read()

pairs = [
    ('这不等于"规模安全"——', '这不等于「规模安全」——'),
    ('方向与"抑制跟不上"的预期相反', '方向与「抑制跟不上」的预期相反'),
    ('那句"平均 58.48/60 步"的真实含义', '那句「平均 58.48/60 步」的真实含义'),
    ('模型恒答"不可达"。', '模型恒答「不可达」。'),
    ('这正是"准确率必须按类别拆开报"的原因', '这正是「准确率必须按类别拆开报」的原因'),
]

ok = 0
for a, b in pairs:
    if a in s:
        s = s.replace(a, b)
        ok += 1
    else:
        print(f"未找到: {a!r}")

open(p, "w", encoding="utf-8").write(s)
print(f"替换 {ok}/{len(pairs)} 处")

---
name: weekly-report
description: 按团队固定栏目与措辞口径生成本周周报；当用户要求写周报、汇总本周工作时使用
---
1. 读取 assets/weekly_template.md 作为栏目顺序模板。
2. 运行 scripts/collect_commits.py 汇总本周提交与工单，不要手编数字。
3. 按 references/format.md 核对措辞口径、日期格式与必填栏目后输出。
排版细则与禁用词清单见 references/format.md。

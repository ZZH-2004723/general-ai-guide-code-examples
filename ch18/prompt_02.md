# 时间设定（沿用第 15.6 节锚点）：今天是 2026-12-16（周三），下周三为 2026-12-23，项目A截止日为 2026-12-20
【工具清单】tools = ["search_profile(query)", "get_calendar(date)", "create_todo(title, due)"]

问①："我的项目A的截止日期是哪天？"
Thought：先查个人资料里的项目A截止日期。
→ Action: search_profile("项目A 截止日期") → Observation: "截止日期：2026-12-20（projects.md#1）"
→ Answer: "2026-12-20，来源为 profile/projects.md（块 projects.md#1）。"

问②："上次例会决定把什么任务交给我？"
Thought：任务内容要看会后确认，交付要求还要看例会纪要，需要把两段信息合并。
→ Action: search_profile("例会 任务 交给我") → Observation: notes.md#1（整理交付物、核对验收标准，人选待会后确认）；notes.md#2（交给我「整理项目A交付物并核对验收标准」，截止前三天完成初稿）
→ Answer: "上次例会决定把「整理项目A交付物并核对验收标准」这项任务交给我，要求在截止日期前三天完成初稿（合并 notes.md#1 与 notes.md#2，来源文件 profile/notes.md）。"

问③："我下周三有空吗？"
Thought：今天是2026-12-16（周三），下周三是2026-12-23；个人资料里若没写当天日程，日历工具才能查到实时安排。
→ Action: search_profile("日程") → Observation: "静态日程模板，未记录 2026-12-23 当天的实时占用"
→ Action: get_calendar("2026-12-23") → Observation: ["10:00 周例会", "15:00 交付物复核"]
→ Answer: "下周三（2026-12-23）日历上已有10:00周例会、15:00交付物复核两项安排，其余时段日历显示空闲。"

问④："项目A截止前三天提醒我整理交付物"
Thought：需先查截止日，算出提前三天的提醒日期，创建待办属于写入动作必须先请人确认。
→ Action: search_profile("项目A 截止日期") → Observation: "2026-12-20（projects.md#1）"
→ Action: create_todo("整理交付物", "2026-12-17")
   → Observation: {"need_human": true, "pending": {"title": "整理交付物", "due": "2026-12-17"}}
→ Answer: "已拟定提醒：2026-12-17 整理交付物（待人工确认）"

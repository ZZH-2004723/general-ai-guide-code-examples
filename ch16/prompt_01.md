离线：profile/*.md → 按小节切分(7块) → embed()(128维哈希模拟向量) → 块列表
在线：question → embed() → retrieve(k=3, owner=user_id, score >= 0.12)
      → 命中块按 "[chunk_id] text" 拼入 Prompt → 离线规则或真实 LLM
      → 从命中块来源回填 sources（文件路径列表）与 source_chunks（块号列表）

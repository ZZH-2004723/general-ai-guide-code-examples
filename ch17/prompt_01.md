调用链：question + user_id → Embedding（同模型同维度）→ 权限过滤 metadata.owner == user_id
      → 向量索引 Top-K 与阈值筛选 → 生成回答并回填 sources（路径）与 source_chunks（块号）

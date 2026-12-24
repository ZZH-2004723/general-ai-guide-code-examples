{
  "train_batch_size": 256,                    # 全局批次：一个优化器步内所有卡消化的总样本数
  "gradient_accumulation_steps": 8,           # 梯度累积步数：攒够8个微批次再更新一次参数
  "fp16": { "enabled": true },                # FP16 混合精度（若硬件支持 BF16，BF16 动态范围大更稳，见第22.2节）
  "zero_optimization": {
    "stage": 3,                               # ZeRO-3：参数、梯度、优化器状态三份冗余都切分
    "offload_optimizer": { "device": "cpu" },  # 优化器状态卸载到CPU内存
    "offload_param": { "device": "cpu" },      # 参数卸载到CPU内存
    "overlap_comm": true,                     # 通信与计算重叠
    "contiguous_gradients": true              # 梯度连续存放减少碎片
  },
  "activation_checkpointing": { "enabled": true }  # 激活检查点：重计算换显存（即第20.3节梯度检查点）
}

# 第10章 · 示例 example_02 · 来源：新版完整正文对应小节
# 功能：import torch
# 依赖：torch（参考版本见 ../requirements.lock.txt）
# 运行：python example_02.py
# 预期输出：见书稿第10章对应段落（本次实跑摘要：8层 Sigmoid 第1层权重平均梯度: 4.996554725522628e-09 | 8层 ReLU    第1层权重平均梯度: 1.556855750095565e-05）
# 实跑状态：A｜在本环境隔离目录实跑通过（Python 3.12.14）（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import torch
import torch.nn as nn

def first_layer_grad(act_name):
    torch.manual_seed(0)
    layers = []
    for _ in range(8):
        layers += [nn.Linear(16, 16), nn.Sigmoid() if act_name == "sigmoid" else nn.ReLU()]
    net = nn.Sequential(*layers, nn.Linear(16, 2))
    x = torch.randn(32, 16)
    loss = nn.CrossEntropyLoss()(net(x), torch.randint(0, 2, (32,)))
    loss.backward()
    return net[0].weight.grad.abs().mean().item()

print("8层 Sigmoid 第1层权重平均梯度:", first_layer_grad("sigmoid"))
print("8层 ReLU    第1层权重平均梯度:", first_layer_grad("relu"))

import os
import torch
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import StepLR
import swanlab  # 导入SwanLab用于实验跟踪
from model import MNISTModel  # 导入我们定义的模型

def train(args, model, device, train_loader, optimizer, epoch):
    """训练函数"""
    model.train()  # 设置模型为训练模式
    for batch_idx, (data, target) in enumerate(train_loader):
        # 将数据和标签移动到指定设备（CPU或GPU）
        data, target = data.to(device), target.to(device)
        
        # 清零梯度
        optimizer.zero_grad()
        # 前向传播
        output = model(data)
        # 计算损失（负对数似然损失）
        loss = F.nll_loss(output, target)
        # 反向传播计算梯度
        loss.backward()
        # 更新参数
        optimizer.step()
        
        # 每100个批次打印一次信息并记录到SwanLab
        if batch_idx % 100 == 0:
            print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
                  f'({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')
            
            # 记录训练损失到SwanLab
            swanlab.log({
                "train/loss": loss.item(),
                "train/batch": batch_idx + (epoch - 1) * len(train_loader)
            })

def test(model, device, test_loader):
    """测试函数，计算模型在测试集上的损失和准确率"""
    model.eval()  # 设置模型为评估模式
    test_loss = 0
    correct = 0
    
    # 不计算梯度，节省内存和计算资源
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            # 累加测试损失
            test_loss += F.nll_loss(output, target, reduction='sum').item()
            # 找到预测概率最大的类别
            pred = output.argmax(dim=1, keepdim=True)
            # 计算正确预测的数量
            correct += pred.eq(target.view_as(pred)).sum().item()

    # 计算平均损失和准确率
    test_loss /= len(test_loader.dataset)
    test_acc = correct / len(test_loader.dataset)
    
    print(f'\nTest set: Average loss: {test_loss:.4f}, '
          f'Accuracy: {correct}/{len(test_loader.dataset)} ({100. * test_acc:.0f}%)\n')
    
    # 记录测试指标到SwanLab
    swanlab.log({
        "test/loss": test_loss,
        "test/accuracy": test_acc
    })
    
    return test_acc

def main():
    # 训练参数配置
    batch_size = 64          # 批次大小
    test_batch_size = 1000   # 测试批次大小
    epochs = 10              # 训练轮数
    lr = 1.0                 # 学习率
    gamma = 0.7              # 学习率衰减因子
    no_cuda = False          # 是否禁用CUDA
    seed = 1                 # 随机种子，保证结果可复现
    save_model = True        # 是否保存模型

    # 初始化SwanLab实验，记录实验参数
    swanlab.init(
        project="mnist-recognizer",  # 项目名称
        experiment_name="cnn-training",  # 实验名称
        config={  # 记录超参数
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": lr,
            "model": "CNN"
        }
    )

    # 配置设备（优先使用CUDA GPU，如果可用）
    use_cuda = not no_cuda and torch.cuda.is_available()
    torch.manual_seed(seed)  # 设置随机种子
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"使用设备: {device}")

    # 数据加载和预处理
    # 转换：将图像转为张量，并进行标准化
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST数据集的均值和标准差
    ])
    
    # 加载MNIST训练集和测试集
    dataset1 = datasets.MNIST('../data', train=True, download=True, transform=transform)
    dataset2 = datasets.MNIST('../data', train=False, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(dataset1, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(dataset2, batch_size=test_batch_size, shuffle=True)

    # 初始化模型、优化器和学习率调度器
    model = MNISTModel().to(device)  # 将模型移动到指定设备
    optimizer = optim.Adadelta(model.parameters(), lr=lr)  # Adadelta优化器
    scheduler = StepLR(optimizer, step_size=1, gamma=gamma)  # 学习率调度器

    # 记录最佳准确率，用于保存性能最好的模型
    best_acc = 0.0
    
    # 训练循环
    for epoch in range(1, epochs + 1):
        train(locals(), model, device, train_loader, optimizer, epoch)  # 训练一个轮次
        current_acc = test(model, device, test_loader)  # 在测试集上评估
        scheduler.step()  # 更新学习率
        
        # 保存性能最好的模型
        if current_acc > best_acc:
            best_acc = current_acc
            if save_model:
                # 创建模型保存目录（如果不存在）
                os.makedirs('../models', exist_ok=True)
                torch.save(model.state_dict(), "../models/best_model.pth")
                print(f"最佳模型已保存，准确率: {best_acc:.4f}")

if __name__ == '__main__':
    main()  # 运行主函数
    
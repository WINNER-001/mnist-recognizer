import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTModel(nn.Module):
    """
    用于MNIST手写体识别的卷积神经网络模型
    包含两个卷积层和两个全连接层
    """

    def __init__(self):
        super(MNISTModel, self).__init__()
        # 第一个卷积层：输入1个通道(灰度图)，输出32个特征图，卷积核大小3x3
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1)
        # 第二个卷积层：输入32个通道，输出64个特征图，卷积核大小3x3
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1)
        # Dropout层：防止过拟合，随机丢弃25%的神经元
        self.dropout1 = nn.Dropout(0.25)
        # 第二个Dropout层：随机丢弃50%的神经元
        self.dropout2 = nn.Dropout(0.5)
        # 全连接层1：输入特征数9216，输出128个特征
        self.fc1 = nn.Linear(9216, 128)
        # 全连接层2：输出10个特征(对应0-9数字)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        """
        前向传播函数：定义数据如何通过网络流动
        参数x: 输入图像张量，形状为(batch_size, 1, 28, 28)
        返回: 网络输出，形状为(batch_size, 10)
        """
        # 卷积 -> ReLU激活 -> 卷积 -> ReLU激活 -> 最大池化
        x = self.conv1(x)  # 卷积操作
        x = F.relu(x)  # ReLU激活函数
        x = self.conv2(x)  # 第二次卷积
        x = F.relu(x)  # 第二次激活
        x = F.max_pool2d(x, 2)  # 2x2最大池化

        # Dropout -> 展平 -> 全连接 -> ReLU -> Dropout -> 输出
        x = self.dropout1(x)  # 防止过拟合
        x = torch.flatten(x, 1)  # 展平特征图为一维向量
        x = self.fc1(x)  # 第一个全连接层
        x = F.relu(x)  # 激活
        x = self.dropout2(x)  # 再次防止过拟合
        x = self.fc2(x)  # 输出层

        # 返回对数softmax结果，方便计算交叉熵损失
        return F.log_softmax(x, dim=1)

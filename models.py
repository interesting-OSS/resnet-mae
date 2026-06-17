import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """ResNet34基础残差块（无瓶颈结构，2个3x3卷积）"""
    expansion = 1  # 残差块输出通道数与输入通道数的比值（ResNet34为1）

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        # 第一个卷积层
        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # 第二个卷积层
        self.conv2 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 下采样（当输入输出通道/尺寸不匹配时，用于调整shortcut维度）
        self.downsample = downsample

    def forward(self, x):
        residual = x  # shortcut路径初始值（恒等映射）

        # 主路径（2个卷积+BN+ReLU）
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # 若需下采样，调整shortcut维度
        if self.downsample is not None:
            residual = self.downsample(x)

        # 残差连接：主路径 + shortcut路径
        out += residual
        out = self.relu(out)

        return out


class ResNet34(nn.Module):
    """完整ResNet34网络结构（适配单通道输入）"""
    def __init__(self, num_classes=10):
        super(ResNet34, self).__init__()
        # 1. 初始卷积层（适配单通道：in_channels=1）
        self.in_channels = 64  # 第一个残差块组的输入通道数
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 2. 残差块组（共4组，分别含3、4、6、3个BasicBlock）
        self.layer1 = self._make_layer(block=BasicBlock, out_channels=64, blocks=3, stride=1)
        self.layer2 = self._make_layer(block=BasicBlock, out_channels=128, blocks=4, stride=2)
        self.layer3 = self._make_layer(block=BasicBlock, out_channels=256, blocks=6, stride=2)
        self.layer4 = self._make_layer(block=BasicBlock, out_channels=512, blocks=3, stride=2)

        # 3. 分类头（全局平均池化 + 全连接）
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # 输出尺寸(1,1)，适配任意输入尺寸
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

        # 4. 初始化权重（确保网络参数合理初始化）
        self._initialize_weights()

    def _make_layer(self, block, out_channels, blocks, stride=1):
        """构建残差块组（循环创建多个BasicBlock）"""
        downsample = None
        # 当stride≠1或输入输出通道不匹配时，创建下采样层
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels=self.in_channels,
                    out_channels=out_channels * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels * block.expansion)
            )

        # 构建当前残差块组
        layers = []
        # 第一个BasicBlock（可能含下采样）
        layers.append(block(
            in_channels=self.in_channels,
            out_channels=out_channels,
            stride=stride,
            downsample=downsample
        ))
        self.in_channels = out_channels * block.expansion  # 更新下一个Block的输入通道数

        # 后续BasicBlock（无下采样，stride=1）
        for _ in range(1, blocks):
            layers.append(block(
                in_channels=self.in_channels,
                out_channels=out_channels
            ))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """初始化网络权重（Kaiming正态分布初始化卷积层，常数初始化BN层）"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """ResNet34前向传播（分类任务）"""
        # 初始卷积+池化
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # 残差块组特征提取
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # 分类头
        x = self.avgpool(x)
        x = torch.flatten(x, 1)  # 展平为(batch_size, 512)
        x = self.fc(x)

        return x

    def get_encoder_features(self, x):
        """MAE预训练专用：提取编码器特征（到layer4输出，不经过分类头）"""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # ResNet34编码器输出：(batch_size, 512, 7, 7)（输入224x224时）

        return x

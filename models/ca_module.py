"""
坐标注意力（CA）模块

参考论文:
    Coordinate Attention for Efficient Mobile Network Design (CVPR 2021)
    https://arxiv.org/abs/2103.02907

该模块通过将通道注意力分解为两个并行的一维特征编码过程，
同时捕获精确位置信息的长距离依赖关系。
"""

import torch
import torch.nn as nn


class CoordAtt(nn.Module):
    """
    坐标注意力模块
    
    参数:
        inp (int): 输入通道数
        oup (int): 输出通道数
        reduction (int): 中间层的通道缩减比例。默认: 32（轻量级），使用 16 可获得更高精度。
    
    示例:
        >>> ca = CoordAtt(inp=256, oup=256, reduction=32)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> out = ca(x)
        >>> print(out.shape)  # torch.Size([1, 256, 32, 32])
    """
    
    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        
        mip = max(8, inp // reduction)
        
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish()
        
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
    
    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        
        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        
        out = identity * a_h * a_w
        
        return out


class CABottleneck(nn.Module):
    """
    带坐标注意力的 Bottleneck 块
    
    这是标准的 ResNet-50 Bottleneck，在最后一个 1x1 卷积（conv3）之后、
    残差连接之前插入 CA 模块。
    
    参数:
        in_channels (int): 输入通道数
        out_channels (int): 中间通道数（输出为 out_channels * expansion）
        stride (int): 3x3 卷积的步长。默认: 1
        reduction (int): CA 缩减比例。默认: 32
    """
    
    expansion = 4
    
    def __init__(self, in_channels, out_channels, stride=1, reduction=32):
        super(CABottleneck, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, 
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        
        self.relu = nn.ReLU(inplace=True)
        
        self.ca = CoordAtt(out_channels * self.expansion, out_channels * self.expansion, 
                          reduction=reduction)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, 
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        out = self.ca(out)
        
        out += self.shortcut(identity)
        out = self.relu(out)
        
        return out

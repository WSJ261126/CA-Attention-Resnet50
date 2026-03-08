"""
CA-ResNet-50 模型单元测试

运行测试: pytest tests/ -v
"""

import unittest
import sys
import os

_src_dir = os.path.join(os.path.dirname(__file__), '..', 'CA注意力机制在Resnet_50的优势研究')
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

import torch
import torch.nn as nn

from ca_module import CoordAtt, CABottleneck
from Resnet_50 import Bottleneck, ResNet50_FromScratch


class TestCoordAtt(unittest.TestCase):
    """坐标注意力模块测试"""
    
    def test_forward_shape(self):
        """测试输出形状与输入形状是否一致"""
        ca = CoordAtt(inp=256, oup=256, reduction=32)
        x = torch.randn(2, 256, 32, 32)
        out = ca(x)
        self.assertEqual(out.shape, x.shape)
    
    def test_different_reductions(self):
        """测试不同缩减比例的CA模块"""
        for reduction in [8, 16, 32]:
            ca = CoordAtt(inp=128, oup=128, reduction=reduction)
            x = torch.randn(1, 128, 16, 16)
            out = ca(x)
            self.assertEqual(out.shape, x.shape)
    
    def test_small_channels(self):
        """测试小通道数的CA模块"""
        ca = CoordAtt(inp=32, oup=32, reduction=32)
        x = torch.randn(1, 32, 8, 8)
        out = ca(x)
        self.assertEqual(out.shape, x.shape)


class TestCABottleneck(unittest.TestCase):
    """带坐标注意力的Bottleneck测试"""
    
    def test_forward_shape(self):
        """测试Bottleneck输出形状是否正确"""
        block = CABottleneck(in_channels=64, out_channels=64, stride=1)
        x = torch.randn(2, 64, 56, 56)
        out = block(x)
        expected_channels = 64 * CABottleneck.expansion  # 256
        self.assertEqual(out.shape, (2, expected_channels, 56, 56))
    
    def test_stride(self):
        """测试stride=2的Bottleneck"""
        block = CABottleneck(in_channels=64, out_channels=64, stride=2)
        x = torch.randn(2, 64, 56, 56)
        out = block(x)
        expected_channels = 64 * CABottleneck.expansion
        self.assertEqual(out.shape, (2, expected_channels, 28, 28))
    
    def test_channel_expansion(self):
        """测试扩展因子是否正确"""
        self.assertEqual(CABottleneck.expansion, 4)


class TestBottleneck(unittest.TestCase):
    """标准ResNet Bottleneck测试"""
    
    def test_forward_shape(self):
        """测试标准Bottleneck前向传播"""
        block = Bottleneck(in_channels=64, out_channels=64, stride=1)
        x = torch.randn(2, 64, 56, 56)
        out = block(x)
        expected_channels = 64 * Bottleneck.expansion
        self.assertEqual(out.shape, (2, expected_channels, 56, 56))
    
    def test_expansion(self):
        """测试扩展因子是否正确"""
        self.assertEqual(Bottleneck.expansion, 4)


class TestResNet50FromScratch(unittest.TestCase):
    """ResNet-50模型测试"""
    
    def setUp(self):
        self.model = ResNet50_FromScratch(num_classes=6, dropout_prob=0.5)
    
    def test_forward_shape(self):
        """测试模型前向传播输出形状"""
        x = torch.randn(2, 3, 224, 224)
        out = self.model(x)
        self.assertEqual(out.shape, (2, 6))
    
    def test_num_parameters(self):
        """测试模型参数量是否在预期范围内"""
        num_params = sum(p.numel() for p in self.model.parameters())
        self.assertGreater(num_params, 20_000_000)  # > 20M
        self.assertLess(num_params, 30_000_000)     # < 30M
    
    def test_different_input_sizes(self):
        """测试不同输入尺寸"""
        for size in [224, 256]:
            x = torch.randn(1, 3, size, size)
            out = self.model(x)
            self.assertEqual(out.shape, (1, 6))
    
    def test_different_num_classes(self):
        """测试不同类别数的模型初始化"""
        for num_classes in [2, 6, 10, 100]:
            model = ResNet50_FromScratch(num_classes=num_classes)
            x = torch.randn(1, 3, 224, 224)
            out = model(x)
            self.assertEqual(out.shape, (1, num_classes))
    
    def test_droppath_disabled(self):
        """测试dropout概率是否正确应用"""
        model = ResNet50_FromScratch(num_classes=6, dropout_prob=0.0)
        model.eval()
        x = torch.randn(1, 3, 224, 224)
        out1 = model(x)
        out2 = model(x)
        self.assertTrue(torch.allclose(out1, out2))


class TestModelGradients(unittest.TestCase):
    """梯度流测试"""
    
    def test_gradients_flow(self):
        """测试梯度是否在模型中正常流动"""
        model = ResNet50_FromScratch(num_classes=6)
        x = torch.randn(2, 3, 224, 224, requires_grad=True)
        out = model(x)
        loss = out.sum()
        loss.backward()
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"No gradient for {name}")


if __name__ == '__main__':
    unittest.main()

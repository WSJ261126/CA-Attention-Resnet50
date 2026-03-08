"""
ResNet-50 基线训练脚本（从零训练）

本脚本在 TrashNet 数据集上从零训练标准 ResNet-50，用于与 CA 增强版本对比。
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from torch.cuda.amp import GradScaler, autocast
import matplotlib.pyplot as plt
import time


os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(config_path="config.yaml"):
    """从 YAML 文件加载配置"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(script_dir, config_path)
    with open(full_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    print(f"Random seed fixed: {seed}")


class Bottleneck(nn.Module):
    """标准 ResNet-50 Bottleneck 块"""
    
    expansion = 4
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(Bottleneck, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, 
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        
        self.relu = nn.ReLU(inplace=True)
        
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
        
        out += self.shortcut(identity)
        out = self.relu(out)
        
        return out


class ResNet50_FromScratch(nn.Module):
    """从零实现的 ResNet-50"""
    
    def __init__(self, num_classes=6, dropout_prob=0.5):
        super(ResNet50_FromScratch, self).__init__()
        
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(64, blocks=3, stride=1)
        self.layer2 = self._make_layer(128, blocks=4, stride=2)
        self.layer3 = self._make_layer(256, blocks=6, stride=2)
        self.layer4 = self._make_layer(512, blocks=3, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout_prob)
        self.fc = nn.Linear(512 * Bottleneck.expansion, num_classes)
        
        self._init_weights()
    
    def _make_layer(self, out_channels, blocks, stride):
        layers = []
        layers.append(Bottleneck(self.in_channels, out_channels, stride))
        self.in_channels = out_channels * Bottleneck.expansion
        
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.in_channels, out_channels, stride=1))
        return nn.Sequential(*layers)
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
        
        for m in self.modules():
            if isinstance(m, Bottleneck):
                nn.init.constant_(m.bn3.weight, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        
        return x


def mixup_data(x, y, alpha=1.0, device='cuda'):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def get_dataloaders(config):
    """根据配置创建数据加载器"""
    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]
    
    aug_config = config['augmentation']['train']
    
    train_transforms = transforms.Compose([
        transforms.Resize((aug_config['resize'], aug_config['resize'])),
        transforms.RandomResizedCrop(config['dataset']['image_size'],
                                     scale=tuple(aug_config['random_crop_scale'])),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(aug_config['rotation']),
        transforms.ColorJitter(
            brightness=aug_config['color_jitter']['brightness'],
            contrast=aug_config['color_jitter']['contrast'],
            saturation=aug_config['color_jitter']['saturation'],
            hue=aug_config['color_jitter']['hue']
        ),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ])
    
    val_config = config['augmentation']['val']
    val_transforms = transforms.Compose([
        transforms.Resize((val_config['resize'], val_config['resize'])),
        transforms.CenterCrop(val_config['center_crop']),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ])
    
    dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', config['dataset']['path'])
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")
    
    full_dataset = datasets.ImageFolder(dataset_path)
    num_data = len(full_dataset)
    indices = list(range(num_data))
    np.random.RandomState(config['train']['seed']).shuffle(indices)
    split = int(config['dataset']['train_split'] * num_data)
    train_idx, val_idx = indices[:split], indices[split:]
    
    train_ds = datasets.ImageFolder(dataset_path, transform=train_transforms)
    val_ds = datasets.ImageFolder(dataset_path, transform=val_transforms)
    
    train_loader = DataLoader(
        Subset(train_ds, train_idx),
        batch_size=config['train']['batch_size'],
        shuffle=True,
        num_workers=config['train']['num_workers'],
        pin_memory=config['train']['pin_memory']
    )
    val_loader = DataLoader(
        Subset(val_ds, val_idx),
        batch_size=config['train']['batch_size'],
        shuffle=False,
        num_workers=config['train']['num_workers'],
        pin_memory=config['train']['pin_memory']
    )
    
    return train_loader, val_loader, full_dataset.classes


class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer,
                 scheduler, device, config):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.scaler = GradScaler() if config['amp']['enabled'] else None
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        self.best_acc = 0.0
        self.save_dir = config['save']['baseline_dir']
        self.config = config
        os.makedirs(self.save_dir, exist_ok=True)
    
    def train_epoch(self, use_mixup=True):
        """训练一个 epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        lam = 1.0
        targets_a = None
        targets_b = None
        
        for inputs, labels in self.train_loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            
            if self.scaler is not None:
                with autocast():
                    if use_mixup:
                        inputs, targets_a, targets_b, lam = mixup_data(
                            inputs, labels, alpha=self.config['mixup']['alpha'], device=self.device
                        )
                        outputs = self.model(inputs)
                        loss = mixup_criterion(self.criterion, outputs, targets_a, targets_b, lam)
                    else:
                        outputs = self.model(inputs)
                        loss = self.criterion(outputs, labels)
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                max_norm=self.config['train']['grad_clip'])
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if use_mixup:
                    inputs, targets_a, targets_b, lam = mixup_data(
                        inputs, labels, alpha=self.config['mixup']['alpha'], device=self.device
                    )
                    outputs = self.model(inputs)
                    loss = mixup_criterion(self.criterion, outputs, targets_a, targets_b, lam)
                else:
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                max_norm=self.config['train']['grad_clip'])
                self.optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            
            if use_mixup and targets_a is not None and targets_b is not None:
                correct += (lam * preds.eq(targets_a).sum().float() +
                           (1 - lam) * preds.eq(targets_b).sum().float()).item()
            else:
                correct += torch.sum(preds == labels.data).item()
            total += inputs.size(0)
        
        return running_loss / total, correct / total
    
    def validate_epoch(self):
        """验证一个 epoch"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                running_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                correct += torch.sum(preds == labels.data).item()
                total += inputs.size(0)
        
        return running_loss / total, correct / total
    
    def fit(self, epochs=200, use_mixup=True):
        """训练模型"""
        print(f"ResNet-50 从零训练 | MixUp={use_mixup} | Epochs={epochs}")
        
        for epoch in range(epochs):
            start_time = time.time()
            train_loss, train_acc = self.train_epoch(use_mixup)
            val_loss, val_acc = self.validate_epoch()
            
            self.scheduler.step()
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            if val_acc > self.best_acc:
                self.best_acc = val_acc
                best_model_path = os.path.join(self.save_dir, 'best_resnet50_scratch.pth')
                torch.save(self.model.state_dict(), best_model_path)
                print(f"New best model saved: {best_model_path} (Acc={self.best_acc:.4f})")
                mark = "*"
            else:
                mark = ""
            
            lr = self.optimizer.param_groups[0]['lr']
            duration = time.time() - start_time
            print(f"Ep {epoch + 1}/{epochs} | T_Loss:{train_loss:.4f} Acc:{train_acc:.4f} | "
                  f"V_Loss:{val_loss:.4f} Acc:{val_acc:.4f} | LR:{lr:.5f} | Time:{duration:.1f}s {mark}")
        
        history_path = os.path.join(self.save_dir, 'training_history.npy')
        np.save(history_path, self.history)
        print(f"Training history saved to: {history_path}")
        
        return self.history
    
    def plot(self, save_fig=True):
        """绘制训练曲线"""
        plt.figure(figsize=(12, 10))
        
        plt.subplot(2, 1, 1)
        plt.plot(self.history['train_acc'], label='Training Acc', color='blue')
        plt.plot(self.history['val_acc'], label='Validation Acc', color='red')
        best_epoch = int(np.argmax(self.history['val_acc']))
        plt.axvline(x=best_epoch, color='green', linestyle='--', label=f'Best (Epoch {best_epoch + 1})')
        plt.title(f'Accuracy (Best: {self.best_acc:.4f})')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(2, 1, 2)
        plt.plot(self.history['train_loss'], label='Training Loss', color='blue')
        plt.plot(self.history['val_loss'], label='Validation Loss', color='red')
        plt.title('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(self.save_dir, 'training_curves.png')
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            print(f"Training curves saved to: {fig_path}")
        
        plt.show()


def main():
    config = load_config()
    seed_everything(config['train']['seed'])
    
    train_loader, val_loader, classes = get_dataloaders(config)
    print(f"Number of classes: {len(classes)}")
    
    print("Initializing ResNet-50 from scratch...")
    model = ResNet50_FromScratch(
        num_classes=len(classes),
        dropout_prob=config['model']['dropout_prob']
    )
    
    pg0, pg1, pg2 = [], [], []
    for k, v in model.named_modules():
        if hasattr(v, "bias") and isinstance(v.bias, nn.Parameter):
            pg2.append(v.bias)
        if isinstance(v, nn.BatchNorm2d) or isinstance(v, nn.LayerNorm):
            pg0.append(v.weight)
        elif hasattr(v, "weight") and isinstance(v.weight, nn.Parameter):
            pg1.append(v.weight)
    
    optimizer = optim.AdamW([
        {'params': pg1, 'weight_decay': config['train']['weight_decay']},
        {'params': pg0, 'weight_decay': 0.0},
        {'params': pg2, 'weight_decay': 0.0}
    ], lr=config['train']['lr'])
    
    epochs = config['train']['epochs']
    main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - config['scheduler']['warmup_epochs'],
        eta_min=config['scheduler']['cosine_eta_min']
    )
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=config['scheduler']['warmup_start_factor'],
        total_iters=config['scheduler']['warmup_epochs']
    )
    
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[config['scheduler']['warmup_epochs']]
    )
    
    criterion = nn.CrossEntropyLoss()
    
    trainer = Trainer(model, train_loader, val_loader, criterion, optimizer,
                      scheduler, device, config)
    
    trainer.fit(epochs=epochs, use_mixup=config['mixup']['enabled'])
    trainer.plot()


if __name__ == '__main__':
    main()

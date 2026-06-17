import os
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score
from torchmetrics import StructuralSimilarityIndexMeasure

from .config import DATASETS_DIR, WEIGHTS_DIR, RESULT_DIR
from .models import ResNet34
from .mae import MAE_Pretrainer
from .utils import create_dirs


class MAE_ResNet34:
    """MAE预训练 + ResNet34分类"""

    def __init__(self, num_classes=10, use_mae_pretrain=True,
                 mae_lr=1e-3, mae_weight_decay=1e-4, mae_epochs=5):
        create_dirs()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.mae_pretrainer = MAE_Pretrainer()
        self.use_mae_pretrain = use_mae_pretrain
        self.mae_lr = mae_lr
        self.mae_weight_decay = mae_weight_decay
        self.mae_epochs = mae_epochs
        self.num_classes = num_classes
        self.mae_save_count = 0

        # 使用自定义ResNet34
        self.model = ResNet34(num_classes=num_classes).to(self.device)
        self.reconstruction_head = self._create_reconstruction_head()  # 适配ResNet34特征维度

        if use_mae_pretrain:
            self.pretrain_mae()

    def _create_reconstruction_head(self):
        """重建头（适配ResNet34的encoder输出：512通道，7x7尺寸）"""
        reconstruction_head = nn.Sequential(
            # 第一步：512→256，保持7x7尺寸
            nn.Conv2d(512, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # 第二步：上采样至14x14（2倍）
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # 第三步：上采样至28x28（2倍）
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # 第四步：上采样至224x224（8倍），最终输出1通道
            nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True),
            nn.Conv2d(64, 1, kernel_size=3, padding=1),
            nn.Tanh()  # 匹配输入归一化范围[-1,1]
        ).to(self.device)
        return reconstruction_head

    def _get_encoder_features(self, x):
        """获取ResNet34的编码器特征（调用ResNet34内置方法）"""
        return self.model.get_encoder_features(x)

    def pretrain_mae(self):
        """MAE预训练"""
        print("开始MAE预训练...")

        transform_pretrain = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))  # 归一化：[-1,1]
        ])

        pretrain_dataset = torchvision.datasets.FashionMNIST(
            root=DATASETS_DIR, train=True, download=True, transform=transform_pretrain
        )
        pretrain_loader = DataLoader(pretrain_dataset, batch_size=64, shuffle=True, num_workers=2)

        mae_img_dir = os.path.join(RESULT_DIR, 'img-mae')

        # 优化器：同时优化ResNet34编码器和重建头
        mae_optimizer = optim.Adam(
            list(self.model.parameters()) + list(self.reconstruction_head.parameters()),
            lr=self.mae_lr,
            weight_decay=self.mae_weight_decay
        )
        reconstruction_criterion = nn.MSELoss()
        ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0, kernel_size=11).to(self.device)

        for epoch in range(self.mae_epochs):
            self.model.train()
            self.reconstruction_head.train()
            total_loss = 0
            total_mse = 0
            total_psnr = 0
            total_ssim = 0

            pretrain_bar = tqdm(pretrain_loader, desc=f'MAE Pre-training Epoch {epoch + 1}/{self.mae_epochs}')
            for images, _ in pretrain_bar:
                images = images.to(self.device)

                # 1. 掩码处理
                masked_images, _ = self.mae_pretrainer.random_masking(images)

                # 2. ResNet34编码器提取特征 + 重建头生成图像
                encoder_features = self._get_encoder_features(masked_images)  # (64,512,7,7)
                reconstructed = self.reconstruction_head(encoder_features)  # (64,1,224,224)

                # 3. 计算训练损失（仅计算非掩码区域）
                batch_size = images.shape[0]
                mask_matrix = torch.ones_like(images)
                patch_size = 16
                num_patches_w = 224 // patch_size
                for i in range(batch_size):
                    indices = torch.randperm(num_patches_w ** 2)[:int(0.75 * num_patches_w ** 2)]
                    for idx in indices:
                        h = (idx // num_patches_w) * patch_size
                        w = (idx % num_patches_w) * patch_size
                        mask_matrix[i, :, h:h + patch_size, w:w + patch_size] = 0
                mask_matrix = mask_matrix.to(self.device)
                train_loss = reconstruction_criterion(reconstructed * (1 - mask_matrix), images * (1 - mask_matrix))

                # 4. 计算重建指标（反归一化后）
                images_denorm = (images + 1.0) / 2.0
                reconstructed_denorm = (reconstructed + 1.0) / 2.0
                mse = torch.nn.functional.mse_loss(reconstructed_denorm, images_denorm)
                psnr = 10 * math.log10(1.0 / (mse.item() + 1e-8))
                ssim = ssim_metric(reconstructed_denorm, images_denorm).item()

                # 5. 反向传播与优化
                mae_optimizer.zero_grad()
                train_loss.backward()
                mae_optimizer.step()

                # 累加指标
                total_loss += train_loss.item()
                total_mse += mse.item()
                total_psnr += psnr
                total_ssim += ssim

                # 进度条显示
                pretrain_bar.set_postfix({
                    'Train Loss': f'{train_loss.item():.4f}',
                    'Recon MSE': f'{mse.item():.4f}',
                    'Recon PSNR': f'{psnr:.2f}',
                    'Recon SSIM': f'{ssim:.4f}'
                })

                # 保存重建对比图
                if self.mae_save_count < 64:
                    masked_denorm = (masked_images + 1.0) / 2.0
                    img_idx = 0
                    original_img = images_denorm[img_idx].detach().cpu().squeeze(0)
                    masked_img = masked_denorm[img_idx].detach().cpu().squeeze(0)
                    recon_img = reconstructed_denorm[img_idx].detach().cpu().squeeze(0)

                    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                    axes[0].imshow(original_img, cmap='gray')
                    axes[0].set_title('Original Image')
                    axes[0].axis('off')
                    axes[1].imshow(masked_img, cmap='gray')
                    axes[1].set_title('Masked Image (75% masked)')
                    axes[1].axis('off')
                    axes[2].imshow(recon_img, cmap='gray')
                    axes[2].set_title('Reconstructed Image')
                    axes[2].axis('off')

                    save_path = os.path.join(mae_img_dir, f'{self.mae_save_count + 1}.png')
                    plt.tight_layout()
                    plt.savefig(save_path, bbox_inches='tight')
                    plt.close()

                    self.mae_save_count += 1

            # 打印epoch平均指标
            avg_loss = total_loss / len(pretrain_loader)
            avg_mse = total_mse / len(pretrain_loader)
            avg_psnr = total_psnr / len(pretrain_loader)
            avg_ssim = total_ssim / len(pretrain_loader)
            print(f'MAE Pre-training Epoch {epoch + 1}/{self.mae_epochs}:')
            print(f'  Average Train Loss: {avg_loss:.4f}, Average Recon MSE: {avg_mse:.4f}')
            print(f'  Average Recon PSNR: {avg_psnr:.2f}, Average Recon SSIM: {avg_ssim:.4f}\n')

        print(f"MAE预训练完成! 共保存 {self.mae_save_count} 张重建对比图至 {mae_img_dir}/")
        del self.reconstruction_head  # 预训练后删除重建头，释放内存

    def setup_finetuning(self, num_classes=10, lr=1e-4, weight_decay=1e-4):
        """微调设置（ResNet34分类头已在初始化时创建，仅需优化器）"""
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        self.class_criterion = nn.CrossEntropyLoss()

    def get_data_loaders(self, batch_size=128):
        """数据加载（FashionMNIST）"""
        transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        train_dataset = torchvision.datasets.FashionMNIST(
            root=DATASETS_DIR, train=True, download=True, transform=transform_train
        )
        test_dataset = torchvision.datasets.FashionMNIST(
            root=DATASETS_DIR, train=False, download=True, transform=transform_test
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

        self.class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
                            'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
        return train_loader, test_loader

    def finetune(self, epochs=15, batch_size=128, lr=1e-4, weight_decay=1e-4):
        """微调"""
        if not hasattr(self, 'optimizer'):
            self.setup_finetuning(lr=lr, weight_decay=weight_decay)

        train_loader, test_loader = self.get_data_loaders(batch_size)
        train_losses, train_accs, test_accs, test_losses = [], [], [], []

        print("开始微调...")
        for epoch in range(epochs):
            self.model.train()
            running_loss, correct, total = 0.0, 0, 0

            train_bar = tqdm(train_loader, desc=f'Finetune Epoch {epoch + 1}/{epochs}')
            for inputs, targets in train_bar:
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(inputs)  # ResNet34分类输出
                loss = self.class_criterion(outputs, targets)
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item()
                _, pred = outputs.max(1)
                total += targets.size(0)
                correct += pred.eq(targets).sum().item()
                train_acc = 100. * correct / total

                train_bar.set_postfix({
                    'Train Loss': f'{loss.item():.4f}',
                    'Train Acc': f'{train_acc:.2f}%'
                })

            avg_train_loss = running_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            train_accs.append(train_acc)

            test_acc, avg_test_loss, all_preds, all_targets = self.evaluate(test_loader)
            test_accs.append(test_acc)
            test_losses.append(avg_test_loss)

            self.scheduler.step()
            print(f'Epoch {epoch + 1}: '
                  f'Train Loss={avg_train_loss:.4f}, Train Acc={train_acc:.2f}%; '
                  f'Test Loss={avg_test_loss:.4f}, Test Acc={test_acc:.2f}%')
            print('-' * 60)

        # 保存训练曲线和混淆矩阵
        self.plot_training_curves(train_losses, test_losses, train_accs, test_accs,
                                  os.path.join(RESULT_DIR, "finetune_curves.png"))
        self.evaluate_test_detailed(all_preds, all_targets,
                                    os.path.join(RESULT_DIR, "confusion_matrix.png"))

        return train_losses, train_accs, test_losses, test_accs

    def evaluate(self, test_loader):
        """评估"""
        self.model.eval()
        correct, total = 0, 0
        running_test_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            test_bar = tqdm(test_loader, desc='Evaluating Test Set', leave=False)
            for inputs, targets in test_bar:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)

                loss = self.class_criterion(outputs, targets)
                running_test_loss += loss.item()

                _, pred = outputs.max(1)
                total += targets.size(0)
                correct += pred.eq(targets).sum().item()

                all_preds.extend(pred.detach().cpu().numpy())
                all_targets.extend(targets.detach().cpu().numpy())

                test_acc = 100. * correct / total
                test_bar.set_postfix({'Test Acc': f'{test_acc:.2f}%', 'Test Loss': f'{loss.item():.4f}'})

        avg_test_loss = running_test_loss / len(test_loader)
        test_acc = 100. * correct / total
        return test_acc, avg_test_loss, np.array(all_preds), np.array(all_targets)

    def evaluate_test_detailed(self, all_preds, all_targets, save_path):
        """测试集详细评估"""
        print("\n" + "=" * 60)
        print("测试集详细评估报告")
        print("=" * 60)

        precision = precision_score(all_targets, all_preds, average='weighted')
        recall = recall_score(all_targets, all_preds, average='weighted')
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0

        print(f"加权精确率 (Weighted Precision): {precision:.4f}")
        print(f"加权召回率 (Weighted Recall):    {recall:.4f}")
        print(f"加权F1分数 (Weighted F1-Score): {f1:.4f}")
        print("\n类别级详细报告:")
        print(classification_report(
            all_targets, all_preds,
            target_names=self.class_names,
            digits=4
        ))

        # 绘制混淆矩阵
        cm = confusion_matrix(all_targets, all_preds)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(cm_normalized, cmap='cividis', vmin=0, vmax=1)

        ax.set_xticks(np.arange(len(self.class_names)))
        ax.set_yticks(np.arange(len(self.class_names)))
        ax.set_xticklabels(self.class_names, rotation=45, ha='right')
        ax.set_yticklabels(self.class_names)

        for i in range(len(self.class_names)):
            for j in range(len(self.class_names)):
                text = ax.text(j, i, f'{cm_normalized[i, j]:.2f}\n({cm[i, j]})',
                               ha="center", va="center",
                               color="white" if cm_normalized[i, j] > 0.5 else "black",
                               fontsize=8)

        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Normalized Probability', rotation=270, labelpad=20)

        ax.set_xlabel('Predicted Class')
        ax.set_ylabel('True Class')
        ax.set_title('Confusion Matrix (Normalized)\n(Values: Normalized Probability / Sample Count)')

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches='tight')
        plt.show()
        print(f"\n混淆矩阵已保存至: {save_path}")

    def plot_training_curves(self, train_losses, test_losses, train_accs, test_accs, save_path):
        """绘制训练曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        epochs = np.arange(1, len(train_losses) + 1)

        # 训练损失
        axes[0, 0].plot(epochs, train_losses, color='#2E86AB', linewidth=2.5, marker='o', markersize=4, label='Train Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Cross-Entropy Loss')
        axes[0, 0].set_title('Training Loss Curve')
        axes[0, 0].grid(True, linestyle='--', alpha=0.7)
        axes[0, 0].legend()

        # 测试损失
        axes[0, 1].plot(epochs, test_losses, color='#A23B72', linewidth=2.5, marker='s', markersize=4, label='Test Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Cross-Entropy Loss')
        axes[0, 1].set_title('Test Loss Curve')
        axes[0, 1].grid(True, linestyle='--', alpha=0.7)
        axes[0, 1].legend()

        # 训练准确率
        axes[1, 0].plot(epochs, train_accs, color='#F18F01', linewidth=2.5, marker='^', markersize=4, label='Train Accuracy')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy (%)')
        axes[1, 0].set_title('Training Accuracy Curve')
        axes[1, 0].grid(True, linestyle='--', alpha=0.7)
        axes[1, 0].legend()
        axes[1, 0].set_ylim(80, 100)

        # 测试准确率
        axes[1, 1].plot(epochs, test_accs, color='#C73E1D', linewidth=2.5, marker='d', markersize=4, label='Test Accuracy')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy (%)')
        axes[1, 1].set_title('Test Accuracy Curve')
        axes[1, 1].grid(True, linestyle='--', alpha=0.7)
        axes[1, 1].legend()
        axes[1, 1].set_ylim(80, 100)

        fig.suptitle('ResNet34 Fine-Tuning Curves (Cross-Entropy Loss)', fontsize=14, y=1.02)

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches='tight')
        plt.show()
        print(f"\n训练曲线已保存至: {save_path}")

    def save_model(self, path=None):
        """保存模型"""
        if path is None:
            os.makedirs(WEIGHTS_DIR, exist_ok=True)
            path = os.path.join(WEIGHTS_DIR, 'resnet34_mae_fashion_mnist.pth')
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'mae_pretrained': self.use_mae_pretrain,
            'num_classes': self.num_classes
        }, path)
        print(f"模型保存至: {path}")

    def load_model(self, path=None):
        """加载模型"""
        if path is None:
            path = os.path.join(WEIGHTS_DIR, 'resnet34_mae_fashion_mnist.pth')
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.use_mae_pretrain = checkpoint.get('mae_pretrained', False)
        self.num_classes = checkpoint.get('num_classes', 10)
        print(f"模型从 {path} 加载完成")

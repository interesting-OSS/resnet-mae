import os
import numpy as np
import matplotlib.pyplot as plt

from .config import RESULT_DIR, WEIGHTS_DIR
from .trainer import MAE_ResNet34


def compare_models(mae_epochs=5, mae_lr=1e-3, mae_weight_decay=1e-4,
                   finetune_epochs=10, finetune_lr=1e-4, finetune_weight_decay=1e-4,
                   batch_size=128):
    """比较MAE预训练与无预训练效果（ResNet34）"""
    print("=== 比较MAE预训练效果（ResNet34） ===")
    print(f"超参数配置: "
          f"MAE轮数={mae_epochs}, MAE学习率={mae_lr}, MAE权重衰减={mae_weight_decay}; "
          f"微调轮数={finetune_epochs}, 微调学习率={finetune_lr}, 微调权重衰减={finetune_weight_decay}; "
          f"批大小={batch_size}")

    # 1. 有MAE预训练的ResNet34
    print("\n1. 训练带MAE预训练的ResNet34...")
    mae_model = MAE_ResNet34(
        use_mae_pretrain=True,
        mae_epochs=mae_epochs,
        mae_lr=mae_lr,
        mae_weight_decay=mae_weight_decay
    )
    mae_train_losses, mae_train_accs, mae_test_losses, mae_test_accs = mae_model.finetune(
        epochs=finetune_epochs,
        batch_size=batch_size,
        lr=finetune_lr,
        weight_decay=finetune_weight_decay
    )
    mae_model.save_model(os.path.join(WEIGHTS_DIR, 'resnet34_with_mae.pth'))

    # 2. 无MAE预训练的ResNet34
    print("\n2. 训练无MAE预训练的ResNet34...")
    normal_model = MAE_ResNet34(use_mae_pretrain=False)
    normal_model.setup_finetuning(
        lr=finetune_lr,
        weight_decay=finetune_weight_decay
    )
    normal_train_losses, normal_train_accs, normal_test_losses, normal_test_accs = normal_model.finetune(
        epochs=finetune_epochs,
        batch_size=batch_size,
        lr=finetune_lr,
        weight_decay=finetune_weight_decay
    )
    normal_model.save_model(os.path.join(WEIGHTS_DIR, 'resnet34_without_mae.pth'))

    # 3. 最终对比
    _, test_loader = normal_model.get_data_loaders(batch_size)
    mae_acc, mae_test_loss, mae_preds, mae_targets = mae_model.evaluate(test_loader)
    normal_acc, normal_test_loss, normal_preds, normal_targets = normal_model.evaluate(test_loader)

    print(f"\n=== 最终对比结果 ===")
    print(f"ResNet34+MAE预训练: 测试准确率={mae_acc:.2f}%, 测试损失={mae_test_loss:.4f}")
    print(f"ResNet34无预训练: 测试准确率={normal_acc:.2f}%, 测试损失={normal_test_loss:.4f}")
    print(f"MAE预训练带来的精度提升: {mae_acc - normal_acc:.2f}%")

    # 保存对比图
    plt.figure(figsize=(10, 6))
    epochs = np.arange(1, finetune_epochs + 1)
    plt.plot(epochs, mae_test_accs, color='#2E86AB', linewidth=3, marker='o', markersize=5,
             label='ResNet34 + MAE Pretrain')
    plt.plot(epochs, normal_test_accs, color='#C73E1D', linewidth=3, marker='s', markersize=5,
             label='ResNet34 Without Pretrain')
    plt.xlabel('Fine-Tuning Epoch')
    plt.ylabel('Test Accuracy (%)')
    plt.title('Test Accuracy Comparison: ResNet34 + MAE vs ResNet34')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=11)
    plt.ylim(80, 95)
    plt.tight_layout()
    compare_save_path = os.path.join(RESULT_DIR, "resnet34_mae_vs_no_mae.png")
    plt.savefig(compare_save_path, bbox_inches='tight')
    plt.show()
    print(f"\n对比图已保存至: {compare_save_path}")


if __name__ == "__main__":
    compare_models(
        mae_epochs=20,
        mae_lr=3e-4,
        mae_weight_decay=1e-4,
        finetune_epochs=30,
        finetune_lr=5e-5,
        finetune_weight_decay=1e-4,
        batch_size=64
    )

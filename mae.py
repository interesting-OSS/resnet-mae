import torch


class MAE_Pretrainer:
    """MAE预训练器：随机Patch掩码"""

    def __init__(self, mask_ratio=0.6):
        self.mask_ratio = mask_ratio
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def random_masking(self, x):
        """对输入图像进行随机Patch掩码

        Args:
            x: 输入图像张量 (batch_size, channels, height, width)

        Returns:
            masked_x: 掩码后的图像
            masks: 掩码矩阵 (batch_size, num_patches)，True表示未掩码
        """
        batch_size, channels, height, width = x.shape
        patch_size = 16
        num_patches_h = height // patch_size
        num_patches_w = width // patch_size
        num_patches = num_patches_h * num_patches_w
        num_masked = int(self.mask_ratio * num_patches)

        masks = []
        reconstructions = []

        for i in range(batch_size):
            indices = torch.randperm(num_patches)[:num_masked]
            mask = torch.ones(num_patches, dtype=torch.bool)
            mask[indices] = False

            masked_x = x[i].clone()
            for idx in indices:
                h_idx = (idx // num_patches_w) * patch_size
                w_idx = (idx % num_patches_w) * patch_size
                masked_x[:, h_idx:h_idx + patch_size, w_idx:w_idx + patch_size] = 0

            masks.append(mask)
            reconstructions.append(masked_x)

        return torch.stack(reconstructions).to(self.device), torch.stack(masks).to(self.device)

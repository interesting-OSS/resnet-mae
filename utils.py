import os
import matplotlib.pyplot as plt
from .config import RESULT_DIR

# 全局绘图样式（科研级）
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 600
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['legend.fontsize'] = 9


def create_dirs():
    """创建结果输出目录"""
    main_dir = RESULT_DIR
    mae_img_dir = os.path.join(main_dir, 'img-mae')
    os.makedirs(main_dir, exist_ok=True)
    os.makedirs(mae_img_dir, exist_ok=True)
    print(f"已创建结果目录：{main_dir}")
    print(f"已创建MAE重建图目录：{mae_img_dir}\n")

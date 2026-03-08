import numpy as np
import matplotlib.pyplot as plt
import os

# ================= 配置区域 =================
# 这里填入你之前代码生成的两个文件夹路径
# 1. 原版 (Baseline) 的路径
baseline_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Resnet_50_training_results')
# 2. CA优化版 (Ours) 的路径
ca_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Resnet_50_CA_results')

# 历史数据文件名 (根据之前代码生成的默认文件名)
baseline_file = 'training_history.npy'
ca_file = 'training_history_ca.npy'  # 注意这里文件名不同


# ===========================================

def load_history(folder, filename):
    path = os.path.join(folder, filename)
    if not os.path.exists(path):
        print(f"❌ 错误：找不到文件 {path}")
        print("请检查文件夹路径是否正确，或者是否运行了完整的训练过程。")
        return None
    # allow_pickle=True 是必须的
    return np.load(path, allow_pickle=True).item()


def plot_comparison():
    # 1. 加载数据
    print("正在加载历史数据...")
    h_base = load_history(baseline_dir, baseline_file)
    h_ca = load_history(ca_dir, ca_file)

    if h_base is None or h_ca is None:
        return

    # 获取最佳精度
    best_base = max(h_base['val_acc'])
    epoch_base = np.argmax(h_base['val_acc']) + 1

    best_ca = max(h_ca['val_acc'])
    epoch_ca = np.argmax(h_ca['val_acc']) + 1

    epochs = range(1, len(h_base['val_acc']) + 1)

    # 2. 开始绘图
    plt.figure(figsize=(12, 10))

    # --- 子图 1: 验证集准确率对比 (Validation Accuracy) ---
    plt.subplot(2, 1, 1)

    # 画 Baseline (蓝色虚线)
    plt.plot(epochs, h_base['val_acc'], color='blue', linestyle='--', alpha=0.7, linewidth=1.5,
             label=f'Baseline (Best: {best_base:.4f} @ Ep{epoch_base})')

    # 画 CA (红色实线 - 强调)
    plt.plot(epochs, h_ca['val_acc'], color='red', linestyle='-', linewidth=2,
             label=f'Ours: CA + Aug (Best: {best_ca:.4f} @ Ep{epoch_ca})')

    # 标注最佳点
    plt.scatter(epoch_base, best_base, color='blue', s=50)
    plt.scatter(epoch_ca, best_ca, color='red', s=50)

    plt.title('Comparison: Validation Accuracy', fontsize=14)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)

    # --- 子图 2: 验证集损失对比 (Validation Loss) ---
    plt.subplot(2, 1, 2)

    # 画 Baseline Loss
    plt.plot(epochs, h_base['val_loss'], color='blue', linestyle='--', alpha=0.6, linewidth=1.5,
             label='Baseline Loss')

    # 画 CA Loss
    plt.plot(epochs, h_ca['val_loss'], color='red', linestyle='-', linewidth=2,
             label='Ours (CA) Loss')

    plt.title('Comparison: Validation Loss', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    # 3. 保存结果
    save_path = 'Comparison_Result_200epoches.png'
    plt.savefig(save_path, dpi=300)
    print(f"✅ 对比图已生成并保存为: {save_path}")
    plt.show()


if __name__ == '__main__':
    plot_comparison()
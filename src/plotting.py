import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import statistics
import os, torch
import numpy as np
from src.constants import *

dims = 6
# plt.style.use(['science', 'ieee'])
plt.rcParams["text.usetex"] = False
plt.rcParams['figure.figsize'] = 6, 2

os.makedirs('plots', exist_ok=True)

def smooth(y, box_pts=1):
    box = np.ones(box_pts)/box_pts
    y_smooth = np.convolve(y, box, mode='same')
    return y_smooth

def plotter(name, y_true, y_pred, ascore, labels, threshold,n_window):
	if 'TranAD' in name: y_true = torch.roll(y_true, 1, 0)
	os.makedirs(os.path.join('plots', name), exist_ok=True)
	pdf = PdfPages(f'plots/{name}/output.pdf')
      
    # 保存 y_pred 和 threshold 为 CSV 文件
	y_pred_df = pd.DataFrame(y_pred)
	threshold_df = pd.DataFrame(threshold)
    
	y_pred_df.to_csv(f'plots/{name}/y_pred.csv', index=False)
	threshold_df.to_csv(f'plots/{name}/threshold.csv', index=False)
	#for dim in range(y_true.shape[1]):
	for dim in range(dims):
		y_t, y_p, l, a_s ,th= y_true[:, dim], y_pred[:, dim], labels[:, dim], ascore[:, dim],threshold[dim]
		fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
		ax1.set_ylabel('Value')
		ax1.set_title(f'Dimension = {dim}')
		# if dim == 0: np.save(f'true{dim}.npy', y_t); np.save(f'pred{dim}.npy', y_p); np.save(f'ascore{dim}.npy', a_s)
		ax1.plot(smooth(y_t), linewidth=0.2, label='True')
		ax1.plot(smooth(y_p), '-', alpha=0.6, linewidth=0.3, label='Predicted')
		ax3 = ax1.twinx()
		ax3.plot(l, '--', linewidth=0.3, alpha=0.5)
		ax3.fill_between(np.arange(l.shape[0]), l, color='blue', alpha=0.3)
		if dim == 0: ax1.legend(ncol=2, bbox_to_anchor=(0.6, 1.02))
		ax2.plot(smooth(a_s), linewidth=0.2, color='g')
        # 绘制阈值线
		if is_number(th):
			ax2.axhline(y=th, color='r', linewidth=0.1, label=f'Threshold at {th}')
		else:
			print(th.shape)
			print(smooth(a_s).shape)
			ax2.plot(th, linewidth=0.1, color='r', label='Threshold')
		ax2.set_xlabel('Timestamp')
		ax2.set_ylabel('Anomaly Score')
		pdf.savefig(fig)
		plt.close()
	pdf.close()


def plotter01(name, y_true, y_pred, ascore,n_window):
	if 'TranAD' in name: y_true = torch.roll(y_true, 1, 0)
	os.makedirs(os.path.join('plots', name), exist_ok=True)
	pdf = PdfPages(f'plots/{name}/output.pdf')
	for dim in range(dims):
		y_t, y_p,  a_s= y_true[:, dim], y_pred[:, dim], ascore[:, dim]
		fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
		ax1.set_ylabel('Value')
		ax1.set_title(f'Dimension = {dim}')
		# if dim == 0: np.save(f'true{dim}.npy', y_t); np.save(f'pred{dim}.npy', y_p); np.save(f'ascore{dim}.npy', a_s)
		ax1.plot(smooth(y_t), linewidth=0.2, label='True')
		ax1.plot(smooth(y_p), '-', alpha=0.6, linewidth=0.3, label='Predicted')
		if dim == 0: ax1.legend(ncol=2, bbox_to_anchor=(0.6, 1.02))
		ax2.plot(smooth(a_s), linewidth=0.2, color='g')
		ax2.set_xlabel('Timestamp')
		ax2.set_ylabel('Anomaly Score')
		pdf.savefig(fig)
		plt.close()
	pdf.close()




import matplotlib.pyplot as plt
import matplotlib

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import os
import matplotlib

# def plotter02(name, lossTfinal, lossFinal, labelsFinal, threshold, f1_curve, k_values, result,n_window):
#     print("画图")
#     matplotlib.rcParams.update({'font.size': 8})  # 设置全局字体大小
#     os.makedirs(os.path.join('plots', name), exist_ok=True)
#     pdf = PdfPages(f'plots/{name}/output_merge001_{lm}_{n_window}.pdf')
#     fig, axes = plt.subplots(4, 1, sharex=False, figsize=(10, 10))  # 设置画布大小和子图数量

#     # 绘制 lossTfinalS
#     axes[0].plot(lossTfinal, linewidth=0.2, label='lossTfinal')
#     axes[0].set_title('lossTfinal')
#     axes[0].set_ylabel('lossTfinal')

#     # 绘制 lossFinal
#     axes[1].plot(lossFinal, linewidth=0.2, color='g', label='lossFinal')
#     axes[1].set_title('lossFinal')
#     axes[1].set_xlabel('Timestamp')
#     axes[1].set_ylabel('lossFinal')
#     if isinstance(threshold, (int, float)):
#         # axes[1].axhline(y=threshold, color='r', linewidth=0.1, label=f'Threshold at {threshold}')
#         axes[1].axhline(y=threshold, color='r', linewidth=0.1, label=f'Threshold')
#     else:
#         axes[1].plot(threshold, linewidth=0.1, color='r', label='Threshold')

#     # 绘制 labelsFinal
#     axes[2].plot(labelsFinal, '-', alpha=0.6, linewidth=0.3, label='labelsFinal')
#     axes[2].set_ylabel('labelsFinal')

#     # 绘制 F1 曲线
#     axes[3].plot(k_values, f1_curve, 'b-', label='F1 Curve')
#     axes[3].fill_between(k_values, f1_curve, color='gray', alpha=0.2, step='post')
#     axes[3].set_title('F1 Score vs K Values')
#     axes[3].set_xlabel('K Values')
#     axes[3].set_ylabel('F1 Score')
#     axes[3].grid(True)
#     axes[3].set_xlim(min(k_values)-0.2, max(k_values)+0.2)
#     axes[3].set_ylim(0, 1)

#     # 添加图例
#     for ax in axes:
#         ax.legend()

#     # 调整子图之间的间距
#     fig.tight_layout(pad=3.0)
#     pdf.savefig(fig)  # 保存当前的图表页
#     plt.close(fig)

#     # 创建一个新的图表页来显示结果
#     fig, ax = plt.subplots(figsize=(10, 2))
#     textstr = '\n'.join([f'{key}: {value}' for key, value in result.items()])
#     ax.text(0.5, 0.5, textstr, transform=ax.transAxes, fontsize=8, verticalalignment='center', horizontalalignment='center')
#     ax.axis('off')
#     pdf.savefig(fig)  # 保存结果页
#     plt.close(fig)

#     pdf.close()
#     print("画了吗？")

def plotter02(name, lossTfinal, lossFinal, labelsFinal, threshold, f1_curve, k_values, result, n_window):
    print("画图")
    matplotlib.rcParams.update({'font.size': 8})  # 设置全局字体大小
    os.makedirs(os.path.join('plots', name), exist_ok=True)

    # 保存 lossFinal 和 threshold 为 npy 文件
    np.save(f'plots/{name}/lossfinal_{lm}_{n_window}.npy', lossFinal)
    np.save(f'plots/{name}/threshold_{lm}_{n_window}.npy', threshold)

    pdf = PdfPages(f'plots/{name}/output_merge001_{lm}_{n_window}.pdf')
    fig, axes = plt.subplots(4, 1, sharex=False, figsize=(10, 10))  # 设置画布大小和子图数量

    # 绘制 lossTfinal
    axes[0].plot(lossTfinal, linewidth=0.2, label='lossTfinal')
    axes[0].set_title('lossTfinal')
    axes[0].set_ylabel('lossTfinal')

    # 绘制 lossFinal
    axes[1].plot(lossFinal, linewidth=0.2, color='g', label='lossFinal')
    axes[1].set_title('lossFinal')
    axes[1].set_xlabel('Timestamp')
    axes[1].set_ylabel('lossFinal')
    if isinstance(threshold, (int, float)):
        axes[1].axhline(y=threshold, color='r', linewidth=0.1, label=f'Threshold')
    else:
        axes[1].plot(threshold, linewidth=0.1, color='r', label='Threshold')

    # 绘制 labelsFinal
    axes[2].plot(labelsFinal, '-', alpha=0.6, linewidth=0.3, label='labelsFinal')
    axes[2].set_ylabel('labelsFinal')

    # 绘制 F1 曲线
    axes[3].plot(k_values, f1_curve, 'b-', label='F1 Curve')
    axes[3].fill_between(k_values, f1_curve, color='gray', alpha=0.2, step='post')
    axes[3].set_title('F1 Score vs K Values')
    axes[3].set_xlabel('K Values')
    axes[3].set_ylabel('F1 Score')
    axes[3].grid(True)
    axes[3].set_xlim(min(k_values)-0.2, max(k_values)+0.2)
    axes[3].set_ylim(0, 1)

    # 添加图例
    for ax in axes:
        ax.legend()

    # 调整子图之间的间距
    fig.tight_layout(pad=3.0)
    pdf.savefig(fig)  # 保存当前的图表页
    plt.close(fig)

    # 创建一个新的图表页来显示结果
    fig, ax = plt.subplots(figsize=(10, 2))
    textstr = '\n'.join([f'{key}: {value}' for key, value in result.items()])
    ax.text(0.5, 0.5, textstr, transform=ax.transAxes, fontsize=8, verticalalignment='center', horizontalalignment='center')
    ax.axis('off')
    pdf.savefig(fig)  # 保存结果页
    plt.close(fig)

    pdf.close()
    print("画了吗？")

	

def is_number(obj):
    return isinstance(obj, (int, float))
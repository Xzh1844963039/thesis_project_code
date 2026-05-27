import json
import matplotlib.pyplot as plt
import pandas as pd

# 读取baseline方法的结果文件
baseline_file_path = "C:/Users/18449/PycharmProjects/PythonProject/cot_evo/out/cot_evo_results.jsonl"

# 读取jsonl文件
baseline_data = []
with open(baseline_file_path, 'r', encoding='utf-8') as f:
    for line in f:
        baseline_data.append(json.loads(line))

# 将baseline数据转换为DataFrame
baseline_df = pd.DataFrame(baseline_data)

# 处理baseline方法的delta_ppl和delta_loss
baseline_df['delta_ppl'] = baseline_df['delta'].apply(lambda x: x.get('ppl', float('nan')) if isinstance(x, dict) else float('nan'))
baseline_df['delta_loss'] = baseline_df['delta'].apply(lambda x: x.get('loss', float('nan')) if isinstance(x, dict) else float('nan'))

# 读取主方法的结果
main_method_file_path = "./out/gapaware_gsm8k.jsonl"
main_method_data = []
with open(main_method_file_path, 'r', encoding='utf-8') as f:
    for line in f:
        main_method_data.append(json.loads(line))

# 将主方法数据转换为DataFrame
main_method_df = pd.DataFrame(main_method_data)

# 处理主方法的delta_ppl和delta_loss
main_method_df['delta_ppl'] = main_method_df['delta'].apply(lambda x: x.get('ppl', float('nan')) if isinstance(x, dict) else float('nan'))
main_method_df['delta_loss'] = main_method_df['delta'].apply(lambda x: x.get('loss', float('nan')) if isinstance(x, dict) else float('nan'))

# 可视化：比较主方法和baseline方法的delta_ppl和delta_loss
plt.figure(figsize=(10, 5))

# 对比delta_ppl
plt.subplot(1, 2, 1)
plt.boxplot([baseline_df['delta_ppl'], main_method_df['delta_ppl']], tick_labels=['Baseline', 'Main Method'])
plt.title('Comparison of Delta PPL (Lower is Better)')
plt.ylabel('Delta PPL')

# 对比delta_loss
plt.subplot(1, 2, 2)
plt.boxplot([baseline_df['delta_loss'], main_method_df['delta_loss']], tick_labels=['Baseline', 'Main Method'])
plt.title('Comparison of Delta Loss (Lower is Better)')
plt.ylabel('Delta Loss')

plt.tight_layout()
plt.show()
import json
import matplotlib.pyplot as plt
import pandas as pd

# 加载baseline方法的结果文件
baseline_file_path = "C:/Users/18449/PycharmProjects/PythonProject/cot_evo/out/cot_evo_results.jsonl"  # 请确保路径正确

# 读取jsonl文件
baseline_data = []
with open(baseline_file_path, 'r', encoding='utf-8') as f:
    for line in f:
        baseline_data.append(json.loads(line))

# 将baseline数据转换为DataFrame
baseline_df = pd.DataFrame(baseline_data)

# 读取主方法的结果（假设你已经有了主方法的结果文件）
# 主方法的结果文件路径
main_method_file_path = "./out/gapaware_gsm8k.jsonl"  # 请确保路径正确

# 读取主方法的结果数据
main_method_data = []
with open(main_method_file_path, 'r', encoding='utf-8') as f:
    for line in f:
        main_method_data.append(json.loads(line))

# 将主方法数据转换为DataFrame
main_method_df = pd.DataFrame(main_method_data)

# 选择比较的指标
# 假设我们对比 delta_ppl 和 delta_loss
# 对于baseline方法，可能需要根据其数据结构做适当调整
baseline_df['delta_ppl'] = baseline_df['delta'].apply(lambda x: x['ppl'] if isinstance(x, dict) else None)
baseline_df['delta_loss'] = baseline_df['delta'].apply(lambda x: x['loss'] if isinstance(x, dict) else None)

# 对主方法做类似的计算
main_method_df['delta_ppl'] = main_method_df['delta'].apply(lambda x: x['ppl'] if isinstance(x, dict) else None)
main_method_df['delta_loss'] = main_method_df['delta'].apply(lambda x: x['loss'] if isinstance(x, dict) else None)

# 可视化：比较主方法和baseline方法的delta_ppl和delta_loss
plt.figure(figsize=(10, 5))

# 对比delta_ppl
plt.subplot(1, 2, 1)
plt.boxplot([baseline_df['delta_ppl'], main_method_df['delta_ppl']], tick_labels=['Baseline', 'Main Method'])
plt.title('Comparison of Delta PPL (Lower is Better)')
plt.ylabel('Delta PPL')

# 对比delta_loss
plt.subplot(1, 2, 2)
plt.boxplot([baseline_df['delta_loss'], main_method_df['delta_loss']], tick_labels=['Baseline', 'Main Method'])
plt.title('Comparison of Delta Loss (Lower is Better)')
plt.ylabel('Delta Loss')

plt.tight_layout()
plt.show()
import json
import matplotlib.pyplot as plt

# 假设你已经读取了 baseline 和 main method 的数据并存储在 baseline_df 和 main_method_df 中

# 读取baseline的delta loss和delta ppl
baseline_delta_loss = baseline_df['delta'].apply(lambda x: x['loss']).tolist()
baseline_delta_ppl = baseline_df['delta'].apply(lambda x: x['ppl']).tolist()

# 读取主方法的delta loss和delta ppl
main_method_delta_loss = main_method_df['delta'].apply(lambda x: x['loss']).tolist()
main_method_delta_ppl = main_method_df['delta'].apply(lambda x: x['ppl']).tolist()

# 确保两者的长度一致，以baseline方法数据量为准
min_len = len(baseline_delta_loss)  # baseline 数据量

# 截取主方法的数据到相同的长度
main_method_delta_loss_aligned = main_method_delta_loss[:min_len]
main_method_delta_ppl_aligned = main_method_delta_ppl[:min_len]

# 绘制散点图
plt.figure(figsize=(8, 8))

# 绘制 Delta Loss 对比图
plt.scatter(baseline_delta_loss, main_method_delta_loss_aligned, color='blue', alpha=0.7, label='Delta Loss')

# 添加参考线 y=x，即如果两者相等，点应该在这条线上
plt.plot([-0.8, 0.2], [-0.8, 0.2], 'k--', label='y=x Reference Line')

# 添加标题和标签
plt.title('Comparison of Delta Loss (Baseline vs Main Method)', fontsize=16)
plt.xlabel('Baseline Delta Loss', fontsize=12)
plt.ylabel('Main Method Delta Loss', fontsize=12)

# 设置横纵坐标的刻度一致
plt.xlim(-0.8, 0.2)
plt.ylim(-0.8, 0.2)

# 添加图例
plt.legend()

# 显示图形
plt.tight_layout()
plt.show()
import matplotlib.pyplot as plt
import numpy as np

# 取出 baseline 和 main_method 的 delta_loss 数据
baseline_delta_loss = baseline_df['delta'].apply(lambda x: x['loss']).tolist()
main_method_delta_loss = main_method_df['delta'].apply(lambda x: x['loss']).tolist()

# 对主方法数据进行随机抽样，使其数量与baseline方法相同
min_len = len(baseline_delta_loss)  # baseline 数据量
sampled_main_method_delta_loss = np.random.choice(main_method_delta_loss, min_len, replace=False)

# 绘制直方图
plt.figure(figsize=(10, 6))

# 绘制 baseline 和 main method 的 delta_loss 直方图
plt.hist(baseline_delta_loss, bins=30, alpha=0.5, label='Baseline Delta Loss', color='blue', edgecolor='black')
plt.hist(sampled_main_method_delta_loss, bins=30, alpha=0.5, label='Main Method Delta Loss', color='green', edgecolor='black')

# 添加标题和标签
plt.title('Histogram of Delta Loss Comparison (Aligned Data Size)', fontsize=16)
plt.xlabel('Delta Loss', fontsize=12)
plt.ylabel('Frequency', fontsize=12)

# 显示图例
plt.legend()

# 显示图形
plt.tight_layout()
plt.show()
import matplotlib.pyplot as plt
import numpy as np

# 确保已经从baseline_df和main_method_df中提取了delta_loss和delta_ppl

# 取出 baseline 和 main_method 的 delta_loss 数据
baseline_delta_loss = baseline_df['delta'].apply(lambda x: x['loss']).tolist()
main_method_delta_loss = main_method_df['delta'].apply(lambda x: x['loss']).tolist()

# 绘制箱型图
plt.figure(figsize=(8, 6))

# 绘制 Delta Loss 对比图
plt.boxplot([baseline_delta_loss, main_method_delta_loss], tick_labels=['Baseline', 'Main Method'])

# 添加标题和标签
plt.title('Comparison of Delta Loss (Boxplot)', fontsize=16)
plt.ylabel('Delta Loss', fontsize=12)

# 显示图形
plt.tight_layout()
plt.show()

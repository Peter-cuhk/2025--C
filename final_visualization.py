import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 美观的配色
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#F2F4F8']

def generate_all_plots():
    """生成所有可视化图表"""
    print("开始生成Y染色体浓度数据可视化...")
    
    # 加载数据
    df = pd.read_csv('problem1_core_modeling_data.csv')
    print(f"数据加载成功：{len(df)} 个样本")
    
    # 1. 基本分布图
    plt.figure(figsize=(16, 10))
    
    plt.subplot(2, 3, 1)
    plt.hist(df['Y染色体浓度（%）'], bins=30, alpha=0.7, color=colors[0], edgecolor='white')
    plt.title('Y染色体浓度分布', fontsize=12, fontweight='bold')
    plt.xlabel('Y染色体浓度 (%)')
    plt.ylabel('频数')
    plt.grid(alpha=0.3)
    
    plt.subplot(2, 3, 2)
    plt.hist(df['检测孕周_连续'], bins=25, alpha=0.7, color=colors[1], edgecolor='white')
    plt.title('检测孕周分布', fontsize=12, fontweight='bold')
    plt.xlabel('检测孕周 (周)')
    plt.ylabel('频数')
    plt.grid(alpha=0.3)
    
    plt.subplot(2, 3, 3)
    plt.hist(df['C'], bins=20, alpha=0.7, color=colors[2], edgecolor='white')
    plt.title('年龄分布', fontsize=12, fontweight='bold')
    plt.xlabel('年龄 (岁)')
    plt.ylabel('频数')
    plt.grid(alpha=0.3)
    
    plt.subplot(2, 3, 4)
    plt.hist(df['K'], bins=25, alpha=0.7, color=colors[3], edgecolor='white')
    plt.title('BMI分布', fontsize=12, fontweight='bold')
    plt.xlabel('BMI (kg/m²)')
    plt.ylabel('频数')
    plt.grid(alpha=0.3)
    
    plt.subplot(2, 3, 5)
    plt.hist(df['有效测序比例'], bins=20, alpha=0.7, color=colors[0], edgecolor='white')
    plt.title('测序质量分布', fontsize=12, fontweight='bold')
    plt.xlabel('有效测序比例')
    plt.ylabel('频数')
    plt.grid(alpha=0.3)
    
    plt.subplot(2, 3, 6)
    # IVF分布
    ivf_counts = df['IVF妊娠方式'].value_counts()
    plt.pie(ivf_counts.values, labels=['自然受孕', 'IVF'], autopct='%1.1f%%', 
           colors=[colors[0], colors[1]], startangle=90)
    plt.title('妊娠方式分布', fontsize=12, fontweight='bold')
    
    plt.suptitle('数据基本分布概览', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('完整分布图.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ 完整分布图.png 生成完成")
    
    # 2. 相关性分析
    plt.figure(figsize=(16, 8))
    
    plt.subplot(2, 2, 1)
    plt.scatter(df['检测孕周_连续'], df['Y染色体浓度（%）'], alpha=0.6, color=colors[0], s=20)
    z = np.polyfit(df['检测孕周_连续'], df['Y染色体浓度（%）'], 1)
    p = np.poly1d(z)
    plt.plot(df['检测孕周_连续'], p(df['检测孕周_连续']), color=colors[2], linewidth=2)
    corr = df['检测孕周_连续'].corr(df['Y染色体浓度（%）'])
    plt.title(f'Y浓度 vs 检测孕周 (r={corr:.3f})', fontweight='bold')
    plt.xlabel('检测孕周 (周)')
    plt.ylabel('Y染色体浓度 (%)')
    plt.grid(alpha=0.3)
    
    plt.subplot(2, 2, 2)
    plt.scatter(df['C'], df['Y染色体浓度（%）'], alpha=0.6, color=colors[1], s=20)
    z = np.polyfit(df['C'], df['Y染色体浓度（%）'], 1)
    p = np.poly1d(z)
    plt.plot(df['C'], p(df['C']), color=colors[2], linewidth=2)
    corr = df['C'].corr(df['Y染色体浓度（%）'])
    plt.title(f'Y浓度 vs 年龄 (r={corr:.3f})', fontweight='bold')
    plt.xlabel('年龄 (岁)')
    plt.ylabel('Y染色体浓度 (%)')
    plt.grid(alpha=0.3)
    
    plt.subplot(2, 2, 3)
    plt.scatter(df['K'], df['Y染色体浓度（%）'], alpha=0.6, color=colors[2], s=20)
    z = np.polyfit(df['K'], df['Y染色体浓度（%）'], 1)
    p = np.poly1d(z)
    plt.plot(df['K'], p(df['K']), color=colors[3], linewidth=2)
    corr = df['K'].corr(df['Y染色体浓度（%）'])
    plt.title(f'Y浓度 vs BMI (r={corr:.3f})', fontweight='bold')
    plt.xlabel('BMI (kg/m²)')
    plt.ylabel('Y染色体浓度 (%)')
    plt.grid(alpha=0.3)
    
    plt.subplot(2, 2, 4)
    plt.scatter(df['有效测序比例'], df['Y染色体浓度（%）'], alpha=0.6, color=colors[3], s=20)
    z = np.polyfit(df['有效测序比例'], df['Y染色体浓度（%）'], 1)
    p = np.poly1d(z)
    plt.plot(df['有效测序比例'], p(df['有效测序比例']), color=colors[0], linewidth=2)
    corr = df['有效测序比例'].corr(df['Y染色体浓度（%）'])
    plt.title(f'Y浓度 vs 测序质量 (r={corr:.3f})', fontweight='bold')
    plt.xlabel('有效测序比例')
    plt.ylabel('Y染色体浓度 (%)')
    plt.grid(alpha=0.3)
    
    plt.suptitle('Y染色体浓度相关性分析', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('相关性分析图.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ 相关性分析图.png 生成完成")
    
    # 3. 分组比较分析
    plt.figure(figsize=(16, 8))
    
    # 年龄分组
    plt.subplot(2, 2, 1)
    age_groups = pd.cut(df['C'], bins=[20, 25, 30, 35, 45], 
                       labels=['21-25', '26-30', '31-35', '36-45'])
    age_means = df.groupby(age_groups)['Y染色体浓度（%）'].mean()
    age_stds = df.groupby(age_groups)['Y染色体浓度（%）'].std()
    
    x_pos = range(len(age_means))
    plt.bar(x_pos, age_means.values, yerr=age_stds.values, capsize=5, 
           color=colors[:len(age_means)], alpha=0.7, edgecolor='white')
    plt.title('不同年龄组的Y染色体浓度', fontweight='bold')
    plt.xlabel('年龄组')
    plt.ylabel('Y染色体浓度 (%) - 均值±标准差')
    plt.xticks(x_pos, age_means.index)
    plt.grid(alpha=0.3, axis='y')
    
    # BMI分组
    plt.subplot(2, 2, 2)
    bmi_groups = pd.cut(df['K'], bins=[25, 30, 35, 40, 50], 
                       labels=['25-30', '30-35', '35-40', '40-50'])
    bmi_means = df.groupby(bmi_groups)['Y染色体浓度（%）'].mean()
    bmi_stds = df.groupby(bmi_groups)['Y染色体浓度（%）'].std()
    
    x_pos = range(len(bmi_means))
    plt.bar(x_pos, bmi_means.values, yerr=bmi_stds.values, capsize=5,
           color=colors[:len(bmi_means)], alpha=0.7, edgecolor='white')
    plt.title('不同BMI组的Y染色体浓度', fontweight='bold')
    plt.xlabel('BMI组 (kg/m²)')
    plt.ylabel('Y染色体浓度 (%) - 均值±标准差')
    plt.xticks(x_pos, bmi_means.index)
    plt.grid(alpha=0.3, axis='y')
    
    # 孕周分组
    plt.subplot(2, 2, 3)
    week_groups = pd.cut(df['检测孕周_连续'], bins=[10, 14, 18, 22, 25], 
                        labels=['10-14周', '14-18周', '18-22周', '22-25周'])
    week_means = df.groupby(week_groups)['Y染色体浓度（%）'].mean()
    week_stds = df.groupby(week_groups)['Y染色体浓度（%）'].std()
    
    x_pos = range(len(week_means))
    plt.bar(x_pos, week_means.values, yerr=week_stds.values, capsize=5,
           color=colors[:len(week_means)], alpha=0.7, edgecolor='white')
    plt.title('不同孕周组的Y染色体浓度', fontweight='bold')
    plt.xlabel('检测孕周组')
    plt.ylabel('Y染色体浓度 (%) - 均值±标准差')
    plt.xticks(x_pos, week_means.index, rotation=45)
    plt.grid(alpha=0.3, axis='y')
    
    # IVF对比
    plt.subplot(2, 2, 4)
    ivf_means = df.groupby('IVF妊娠方式')['Y染色体浓度（%）'].mean()
    ivf_stds = df.groupby('IVF妊娠方式')['Y染色体浓度（%）'].std()
    ivf_counts = df.groupby('IVF妊娠方式').size()
    
    labels = ['自然受孕', 'IVF/人工授精']
    x_pos = range(len(ivf_means))
    bars = plt.bar(x_pos, ivf_means.values, yerr=ivf_stds.values, capsize=5,
                  color=colors[:2], alpha=0.7, edgecolor='white')
    
    # 添加样本数标注
    for i, (bar, count) in enumerate(zip(bars, ivf_counts.values)):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f'n={count}', ha='center', va='bottom', fontweight='bold')
    
    plt.title('不同妊娠方式的Y染色体浓度', fontweight='bold')
    plt.xlabel('妊娠方式')
    plt.ylabel('Y染色体浓度 (%) - 均值±标准差')
    plt.xticks(x_pos, labels)
    plt.grid(alpha=0.3, axis='y')
    
    plt.suptitle('分组比较分析', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('分组比较分析图.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ 分组比较分析图.png 生成完成")
    
    # 4. 统计报告
    print("\n" + "="*60)
    print("Y染色体浓度数据分析报告")
    print("="*60)
    
    print(f"\n【基本统计】")
    print(f"样本总数：{len(df)}")
    print(f"Y染色体浓度：{df['Y染色体浓度（%）'].mean():.4f} ± {df['Y染色体浓度（%）'].std():.4f}")
    print(f"范围：{df['Y染色体浓度（%）'].min():.4f} - {df['Y染色体浓度（%）'].max():.4f}")
    
    print(f"\n【相关性分析】")
    correlations = df[['Y染色体浓度（%）', '检测孕周_连续', 'C', 'K', '有效测序比例']].corr()['Y染色体浓度（%）']
    print(f"与检测孕周：r = {correlations['检测孕周_连续']:.4f}")
    print(f"与年龄：r = {correlations['C']:.4f}")
    print(f"与BMI：r = {correlations['K']:.4f}")
    print(f"与测序质量：r = {correlations['有效测序比例']:.4f}")
    
    print(f"\n【关键发现】")
    strongest_corr = correlations.abs().drop('Y染色体浓度（%）').idxmax()
    strongest_value = correlations[strongest_corr]
    var_names = {'检测孕周_连续': '检测孕周', 'C': '年龄', 'K': 'BMI', '有效测序比例': '测序质量'}
    print(f"最强相关因素：{var_names[strongest_corr]} (r = {strongest_value:.4f})")
    
    high_age = (df['C'] > 35).sum()
    print(f"高龄孕妇（>35岁）：{high_age} 例 ({high_age/len(df)*100:.1f}%)")
    
    high_bmi = (df['K'] > 35).sum()
    print(f"高BMI（>35）：{high_bmi} 例 ({high_bmi/len(df)*100:.1f}%)")
    
    ivf_count = (df['IVF妊娠方式'] == 1).sum()
    print(f"IVF妊娠：{ivf_count} 例 ({ivf_count/len(df)*100:.1f}%)")
    
    print(f"\n【生成的图表文件】")
    print("✓ 完整分布图.png - 各变量的分布情况")
    print("✓ 相关性分析图.png - Y染色体浓度与各因素的关系")
    print("✓ 分组比较分析图.png - 不同分组间的Y染色体浓度比较")
    print("="*60)

if __name__ == "__main__":
    generate_all_plots()

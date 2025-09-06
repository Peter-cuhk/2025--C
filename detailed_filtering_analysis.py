import pandas as pd
import numpy as np

print("="*60)
print("详细的数据筛选步骤分析")
print("="*60)

# 读取原始数据
df = pd.read_excel("附件.xlsx")

# 建立列名映射
column_mapping = {
    '序号': 'A', '孕妇代码': 'B', '年龄': 'C', '身高': 'D', '体重': 'E',
    '末次月经': 'F', 'IVF妊娠': 'G', '检测日期': 'H', '检测抽血次数': 'I',
    '检测孕周': 'J', '孕妇BMI': 'K', '原始读段数': 'L',
    '在参考基因组上比对的比例': 'M', '重复读段的比例': 'N',
    '唯一比对的读段数  ': 'O', 'GC含量': 'P',
    '13号染色体的Z值': 'Q', '18号染色体的Z值': 'R',
    '21号染色体的Z值': 'S', 'X染色体的Z值': 'T',
    'Y染色体的Z值': 'U', 'Y染色体浓度': 'V', 'X染色体浓度': 'W',
    '13号染色体的GC含量': 'X', '18号染色体的GC含量': 'Y',
    '21号染色体的GC含量': 'Z', '被过滤掉读段数的比例': 'AA',
    '染色体的非整倍体': 'AB', '怀孕次数': 'AC', '生产次数': 'AD',
    '胎儿是否健康': 'AE'
}

df.rename(columns=column_mapping, inplace=True)
print(f"步骤0 - 原始数据：{len(df)} 个样本")

# 转换数值列
numeric_columns = ['C', 'K', 'L', 'O', 'P', 'V', 'AC', 'AD']
for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# 步骤1：筛选Y染色体浓度非空的样本（男胎）
step1_df = df[df["V"].notna()].copy()
print(f"步骤1 - 筛选男胎（Y浓度非空）：{len(step1_df)} 个样本，剔除了 {len(df) - len(step1_df)} 个")

# 步骤2：Y染色体浓度范围筛选（0%~20%）
step2_df = step1_df[(step1_df["V"] >= 0) & (step1_df["V"] <= 20)].copy()
print(f"步骤2 - Y浓度范围筛选（0%~20%）：{len(step2_df)} 个样本，剔除了 {len(step1_df) - len(step2_df)} 个")

# 步骤3：检测孕周转换和筛选
def parse_gestational_week(week_str):
    if pd.isna(week_str) or "w+" not in str(week_str):
        return np.nan
    try:
        week_part, day_part = str(week_str).split("w+")
        return float(week_part) + float(day_part) / 7
    except:
        return np.nan

step2_df["检测孕周_连续"] = step2_df["J"].apply(parse_gestational_week)

# 检查孕周转换的情况
valid_weeks = step2_df["检测孕周_连续"].notna().sum()
print(f"步骤3a - 孕周转换：{valid_weeks} 个成功转换，{len(step2_df) - valid_weeks} 个转换失败")

step3_df = step2_df[(step2_df["检测孕周_连续"] >= 10) & (step2_df["检测孕周_连续"] <= 25)].copy()
print(f"步骤3b - 孕周范围筛选（10~25周）：{len(step3_df)} 个样本，剔除了 {len(step2_df) - len(step3_df)} 个")

# 步骤4：测序质量筛选
step3_df["有效测序比例"] = step3_df["O"] / step3_df["L"].replace(0, np.nan)

# 检查测序比例计算
valid_seq_ratio = step3_df["有效测序比例"].notna().sum()
print(f"步骤4a - 测序比例计算：{valid_seq_ratio} 个成功，{len(step3_df) - valid_seq_ratio} 个失败")

step4_df = step3_df[step3_df["有效测序比例"] >= 0.5].copy()
print(f"步骤4b - 测序质量筛选（≥0.5）：{len(step4_df)} 个样本，剔除了 {len(step3_df) - len(step4_df)} 个")

# 步骤5：GC含量筛选
step4_df["GC含量是否正常"] = ((step4_df["P"] >= 0.40) & (step4_df["P"] <= 0.60)).astype(int)

# 检查GC含量分布
gc_normal = (step4_df["GC含量是否正常"] == 1).sum()
print(f"步骤5a - GC含量正常样本：{gc_normal} 个，异常 {len(step4_df) - gc_normal} 个")

step5_df = step4_df[step4_df["GC含量是否正常"] == 1].copy()
print(f"步骤5b - GC含量筛选（40%~60%）：{len(step5_df)} 个样本，剔除了 {len(step4_df) - len(step5_df)} 个")

# 最终检查关键变量缺失
final_check_vars = ['C', 'K', 'Y染色体浓度（%）', '检测孕周_连续']
step5_df.rename(columns={"V": "Y染色体浓度（%）"}, inplace=True)

print(f"\n最终数据质量检查：")
for var in final_check_vars:
    if var in step5_df.columns:
        missing = step5_df[var].isna().sum()
        print(f"  {var}: {missing} 个缺失值")

# 最终建模数据
final_df = step5_df.dropna(subset=[col for col in final_check_vars if col in step5_df.columns])
print(f"\n最终建模数据：{len(final_df)} 个样本")

print(f"\n总结：")
print(f"原始数据 → 最终数据：{len(df)} → {len(final_df)} （保留率：{len(final_df)/len(df)*100:.1f}%）")
print(f"主要损失来源：")
print(f"  - 检测孕周范围外：{len(step2_df) - len(step3_df)} 个")
print(f"  - 测序质量不达标：{len(step3_df) - len(step4_df)} 个")
print(f"  - GC含量异常：{len(step4_df) - len(step5_df)} 个")

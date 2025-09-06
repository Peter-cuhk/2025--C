import pandas as pd
import numpy as np
from datetime import datetime

# -------------------------- 1. 读取原始数据 & 基础配置 --------------------------
# 读取Excel文件并建立列名映射
print("正在读取Excel文件...")
df = pd.read_excel("附件.xlsx")

# 创建列名映射（实际中文列名 -> 英文代码）
column_mapping = {
    '序号': 'A',
    '孕妇代码': 'B', 
    '年龄': 'C',
    '身高': 'D',
    '体重': 'E',
    '末次月经': 'F',
    'IVF妊娠': 'G',
    '检测日期': 'H',
    '检测抽血次数': 'I',
    '检测孕周': 'J',
    '孕妇BMI': 'K',
    '原始读段数': 'L',
    '在参考基因组上比对的比例': 'M',
    '重复读段的比例': 'N',
    '唯一比对的读段数  ': 'O',  # 注意这里有额外空格
    'GC含量': 'P',
    '13号染色体的Z值': 'Q',
    '18号染色体的Z值': 'R',
    '21号染色体的Z值': 'S',
    'X染色体的Z值': 'T',
    'Y染色体的Z值': 'U',
    'Y染色体浓度': 'V',
    'X染色体浓度': 'W',
    '13号染色体的GC含量': 'X',
    '18号染色体的GC含量': 'Y',
    '21号染色体的GC含量': 'Z',
    '被过滤掉读段数的比例': 'AA',
    '染色体的非整倍体': 'AB',
    '怀孕次数': 'AC',
    '生产次数': 'AD',
    '胎儿是否健康': 'AE'
}

# 重命名列名以便后续处理
df.rename(columns=column_mapping, inplace=True)

print(f"原始数据总样本数：{len(df)}")
print("列名映射完成")

# 数据类型转换（移除日期解析，因为不再需要计算实际孕周）
print("正在处理数据类型...")
# 转换数值列
numeric_columns = ['C', 'K', 'L', 'O', 'P', 'V', 'AC', 'AD']
for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')


# -------------------------- 2. 筛选男胎 & Y染色体浓度（0%~20%） --------------------------
# 男胎：V列（Y染色体浓度）非空；Y浓度范围：0%~20%（文献标准）
male_df = df[df["V"].notna()].copy()  # 筛选男胎
male_df = male_df[(male_df["V"] >= 0) & (male_df["V"] <= 20)]  # 筛选Y浓度有效范围
male_df.rename(columns={"V": "Y染色体浓度（%）"}, inplace=True)  # 重命名便于识别
print(f"筛选后男胎样本数（Y浓度0%~20%）：{len(male_df)}")


# -------------------------- 3. 转换检测孕周格式为连续数值 --------------------------
# 处理J列格式（例："11w+6" → 11 + 6/7 ≈ 11.86周）
def parse_gestational_week(week_str):
    if pd.isna(week_str) or "w+" not in str(week_str):
        return np.nan
    week_part, day_part = str(week_str).split("w+")
    return float(week_part) + float(day_part) / 7

# 转换孕周 + 保留10~25周（临床NIPT常规检测区间）
male_df["检测孕周_连续"] = male_df["J"].apply(parse_gestational_week)
male_df = male_df[(male_df["检测孕周_连续"] >= 10) & (male_df["检测孕周_连续"] <= 25)]
print(f"转换孕周后有效样本数（10~25周）：{len(male_df)}")


# -------------------------- 4. 计算衍生变量：实际孕周（检测后发现与检测孕周高度相关，故不使用） --------------------------
# 经检测发现实际孕周与检测孕周相关性高达0.9777，且实际孕周缺失率42.7%
# 为简化模型并避免冗余变量，此步骤仅作记录，不纳入最终建模数据
"""
def calculate_actual_week(row):
    if pd.isna(row["F"]) or pd.isna(row["H"]):
        return np.nan  # 日期缺失则标记为NaN
    days_diff = (row["H"] - row["F"]).days
    return round(days_diff / 7, 2)  # 保留2位小数

male_df["实际孕周"] = male_df.apply(calculate_actual_week, axis=1)
male_df["实际孕周_是否缺失"] = male_df["实际孕周"].isna().astype(int)
"""
print(f"跳过实际孕周计算（与检测孕周高度相关且缺失率高）")


# -------------------------- 5. 剔除测序失败样本 + GC含量筛选 --------------------------
# 5.1 计算有效测序比例（唯一比对读段数/总读段数），剔除比例<0.5的测序失败样本
male_df["有效测序比例"] = male_df["O"] / male_df["L"].replace(0, np.nan)  # 避免除以0
male_df = male_df[male_df["有效测序比例"] >= 0.5]  # 剔除测序失败（有效比例<0.5）

# 5.2 筛选GC含量（40%~60%，临床测序质量标准）
# 注意：GC含量是以小数形式存储（如0.4表示40%），需要转换筛选条件
print(f"GC含量范围：{male_df['P'].min():.4f} ~ {male_df['P'].max():.4f}")
male_df = male_df[(male_df["P"] >= 0.40) & (male_df["P"] <= 0.60)]  # 仅保留GC正常样本（不创建新变量）
print(f"剔除测序失败+GC筛选后有效样本数：{len(male_df)}")


# -------------------------- 6. 新增衍生变量：IVF妊娠方式 --------------------------
# IVF妊娠方式（1=辅助生殖，0=自然受孕，NaN=未记录）
def encode_ivf(pregnancy_type):
    if pd.isna(pregnancy_type):
        return np.nan
    pregnancy_type = str(pregnancy_type).lower()
    # 包含"ivf"或"人工授精"均视为辅助生殖
    if "ivf" in pregnancy_type or "人工授精" in pregnancy_type:
        return 1
    elif "自然受孕" in pregnancy_type:
        return 0
    else:
        return np.nan

male_df["IVF妊娠方式"] = male_df["G"].apply(encode_ivf)
print(f"衍生变量新增完成：IVF妊娠方式（缺失{male_df['IVF妊娠方式'].isna().sum()}个）")


# -------------------------- 7. 生成专项分类Excel表 --------------------------
# 7.1 表1：BMI极端值样本表（BMI<18.5 或 BMI>45，WHO标准）
bmi_extreme_df = male_df[
    (male_df["K"] < 18.5) | (male_df["K"] > 45)
][["A", "B", "K", "C", "J", "Y染色体浓度（%）"]].copy()  # 保留指定列
bmi_extreme_df.rename(columns={"K": "BMI", "C": "年龄", "J": "检测孕周"}, inplace=True)
bmi_extreme_df.to_excel(
    "BMI极端值样本表.xlsx",
    index=False,
    engine="openpyxl"  # 需安装openpyxl：pip install openpyxl
)
print(f"BMI极端值样本表生成完成，样本数：{len(bmi_extreme_df)}")

# 7.2 表2：高龄孕妇样本表（年龄>35岁，临床高龄标准）
elderly_df = male_df[male_df["C"] > 35][
    ["A", "B", "C", "K", "Y染色体浓度（%）", "IVF妊娠方式"]
].copy()
elderly_df.rename(columns={"C": "年龄", "K": "BMI"}, inplace=True)
elderly_df.to_excel(
    "高龄孕妇样本表.xlsx",
    index=False,
    engine="openpyxl"
)
print(f"高龄孕妇样本表生成完成，样本数：{len(elderly_df)}")


# -------------------------- 8. 输出核心建模数据（CSV） --------------------------
# 保留建模关键列，剔除无关列
core_columns = [
    "A", "B",  # 基础标识：样本序号、孕妇代码
    "检测孕周_连续",  # 孕周（移除实际孕周，因其与检测孕周高度相关且缺失率高）
    "C", "K",  # 基础指标：年龄、BMI
    "Y染色体浓度（%）",  # 因变量
    "有效测序比例",  # 测序质量（移除GC含量是否正常）
    "IVF妊娠方式"  # 衍生变量（移除孕产史复杂度）
]
modeling_df = male_df[core_columns].copy()
# 剔除关键变量（Y浓度、检测孕周、BMI）缺失的样本
modeling_df = modeling_df.dropna(subset=["Y染色体浓度（%）", "检测孕周_连续", "K"])
modeling_df.to_csv("problem1_core_modeling_data.csv", index=False, encoding="utf-8-sig")
print(f"核心建模数据CSV生成完成，最终有效样本数：{len(modeling_df)}")


# -------------------------- 9. 输出处理总结 --------------------------
print("\n" + "="*50)
print("数据处理总结：")
print(f"1. 核心建模数据（CSV）：problem1_core_modeling_data.csv → {len(modeling_df)}个样本")
print(f"2. BMI极端值表（Excel）：BMI极端值样本表.xlsx → {len(bmi_extreme_df)}个样本")
print(f"3. 高龄孕妇表（Excel）：高龄孕妇样本表.xlsx → {len(elderly_df)}个样本")
print("="*50)
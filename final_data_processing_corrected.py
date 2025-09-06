import pandas as pd
import numpy as np
from datetime import datetime

def process_complete_data_final():
    """按照需求文档完整处理数据（最终修正版）"""
    
    log_messages = []
    
    try:
        # 读取原始数据
        df = pd.read_excel('附件.xlsx')
        log_messages.append(f"数据读取成功，形状: {df.shape}")
        
        # 创建处理后的数据副本
        df_processed = df.copy()
        
        # 1. 根据Y染色体浓度推断性别（男胎Y染色体浓度 > 0）
        if 'Y染色体浓度' in df_processed.columns:
            df_processed['推断性别'] = df_processed['Y染色体浓度'].apply(
                lambda x: '男' if pd.notna(x) and x > 0 else '女'
            )
            
            # Y染色体浓度筛选 (0-20%, 男胎)
            male_mask = df_processed['推断性别'] == '男'
            y_range_mask = (df_processed['Y染色体浓度'] >= 0) & (df_processed['Y染色体浓度'] <= 20)
            df_filtered = df_processed[male_mask & y_range_mask].copy()
            log_messages.append(f"Y染色体浓度筛选后样本数: {len(df_filtered)} (原始: {len(df_processed)})")
        else:
            df_filtered = df_processed.copy()
            log_messages.append("未找到Y染色体浓度列，跳过性别筛选")
        
        # 2. 处理孕周信息
        if '检测孕周' in df_filtered.columns:
            def parse_gestational_week(week_str):
                if pd.isna(week_str):
                    return np.nan
                try:
                    if isinstance(week_str, str):
                        if '+' in week_str:
                            parts = week_str.split('+')
                            weeks = int(parts[0])
                            days = int(parts[1]) if len(parts) > 1 else 0
                            return weeks + days/7
                        else:
                            return float(week_str)
                    else:
                        return float(week_str)
                except:
                    return np.nan
            
            df_filtered['连续孕周'] = df_filtered['检测孕周'].apply(parse_gestational_week)
            log_messages.append("孕周转换完成")
        
        # 3. GC含量质量控制（GC含量是小数形式，0.4-0.6对应40-60%）
        if 'GC含量' in df_filtered.columns:
            gc_mask = (df_filtered['GC含量'] >= 0.4) & (df_filtered['GC含量'] <= 0.6)
            df_qc = df_filtered[gc_mask].copy()
            log_messages.append(f"GC含量质控后样本数: {len(df_qc)} (质控前: {len(df_filtered)})")
        else:
            df_qc = df_filtered.copy()
        
        # 4. 序列质量控制
        if '在参考基因组上比对的比例' in df_qc.columns:
            mapping_mask = df_qc['在参考基因组上比对的比例'] >= 0.8
            df_qc2 = df_qc[mapping_mask].copy()
            log_messages.append(f"序列比对质控后样本数: {len(df_qc2)} (质控前: {len(df_qc)})")
        else:
            df_qc2 = df_qc.copy()
        
        # 5. 数据类型修正和编码
        # 处理怀孕次数（'≥3' -> 3）
        if '怀孕次数' in df_qc2.columns:
            df_qc2['怀孕次数_数值'] = df_qc2['怀孕次数'].apply(
                lambda x: 3 if x == '≥3' else int(x) if pd.notna(x) else 0
            )
        
        # 处理IVF妊娠（编码为Y/N）
        if 'IVF妊娠' in df_qc2.columns:
            df_qc2['IVF妊娠_编码'] = df_qc2['IVF妊娠'].apply(
                lambda x: 'Y' if 'IVF' in str(x) or 'IUI' in str(x) else 'N'
            )
            log_messages.append(f"IVF妊娠分布: {df_qc2['IVF妊娠_编码'].value_counts().to_dict()}")
        
        # 6. 计算妊娠复杂程度（修正版）
        def calculate_pregnancy_complexity_corrected(row):
            score = 0
            
            # 年龄因素
            if pd.notna(row.get('年龄')):
                age = row['年龄']
                if age >= 35:
                    score += 2
                elif age <= 20:
                    score += 1
            
            # BMI因素
            bmi = row.get('孕妇BMI')
            if pd.notna(bmi):
                if bmi >= 30 or bmi < 18.5:
                    score += 2
                elif bmi >= 25:
                    score += 1
            
            # IVF因素
            if row.get('IVF妊娠_编码') == 'Y':
                score += 1
            
            # 多次妊娠（使用数值化后的列）
            pregnancy_count = row.get('怀孕次数_数值', 0)
            if pregnancy_count >= 3:
                score += 1
            
            # 分类
            if score >= 4:
                return '高风险'
            elif score >= 2:
                return '中风险'
            else:
                return '低风险'
        
        df_qc2['妊娠复杂程度'] = df_qc2.apply(calculate_pregnancy_complexity_corrected, axis=1)
        log_messages.append("妊娠复杂程度计算完成")
        log_messages.append(f"妊娠复杂程度分布: {df_qc2['妊娠复杂程度'].value_counts().to_dict()}")
        
        # 7. 创建建模用核心变量
        core_vars = [
            '孕妇代码', '年龄', '身高', '体重', '孕妇BMI', 
            'Y染色体浓度', 'X染色体浓度', '检测孕周', 'GC含量',
            '在参考基因组上比对的比例', '重复读段的比例', 
            'IVF妊娠_编码', '妊娠复杂程度', '怀孕次数_数值'
        ]
        
        # 添加计算得到的变量
        if '连续孕周' in df_qc2.columns:
            core_vars.append('连续孕周')
        
        # 筛选存在的变量
        available_vars = [var for var in core_vars if var in df_qc2.columns]
        df_modeling = df_qc2[available_vars].copy()
        
        # 8. 创建特殊样本表
        # BMI极端值样本表
        if '孕妇BMI' in df_qc2.columns:
            extreme_bmi = df_qc2[(df_qc2['孕妇BMI'] < 18.5) | (df_qc2['孕妇BMI'] >= 30)].copy()
            if len(extreme_bmi) > 0:
                extreme_bmi_vars = ['孕妇代码', '年龄', '孕妇BMI', 'Y染色体浓度', '妊娠复杂程度']
                extreme_bmi_table = extreme_bmi[extreme_bmi_vars].copy()
                extreme_bmi_table.to_excel('BMI极端值样本表_最终版.xlsx', index=False)
                log_messages.append(f"BMI极端值样本表已保存，共{len(extreme_bmi_table)}个样本")
            else:
                log_messages.append("未发现BMI极端值样本")
        
        # 高龄孕妇样本表
        elderly_pregnant = df_qc2[df_qc2['年龄'] >= 35].copy()
        if len(elderly_pregnant) > 0:
            elderly_vars = ['孕妇代码', '年龄', 'Y染色体浓度', 'IVF妊娠_编码', '妊娠复杂程度']
            elderly_table = elderly_pregnant[elderly_vars].copy()
            elderly_table.to_excel('高龄孕妇样本表_最终版.xlsx', index=False)
            log_messages.append(f"高龄孕妇样本表已保存，共{len(elderly_table)}个样本")
        else:
            log_messages.append("未发现高龄孕妇样本")
        
        # 9. 保存最终数据
        df_qc2.to_csv('完整处理数据_最终版.csv', index=False, encoding='utf-8-sig')
        df_modeling.to_csv('建模核心数据_最终版.csv', index=False, encoding='utf-8-sig')
        
        # 10. 生成数据质量报告
        quality_report = f"""
数据处理质量报告（最终版）
==========================

原始数据概况:
- 总样本数: {len(df)}
- 总变量数: {len(df.columns)}

数据筛选流程:
1. Y染色体浓度筛选 (男胎，0-20%): {len(df_filtered)}个样本
2. GC含量质控 (40-60%): {len(df_qc)}个样本  
3. 序列比对质控 (≥80%): {len(df_qc2)}个样本

数据质量指标:
- 最终建模样本数: {len(df_qc2)}
- 数据保留率: {len(df_qc2)/len(df)*100:.1f}%
- 核心变量数: {len(available_vars)}

样本特征分布:
- 年龄范围: {df_qc2['年龄'].min()}-{df_qc2['年龄'].max()}岁 (平均: {df_qc2['年龄'].mean():.1f}岁)
- BMI范围: {df_qc2['孕妇BMI'].min():.1f}-{df_qc2['孕妇BMI'].max():.1f} (平均: {df_qc2['孕妇BMI'].mean():.1f})
- Y染色体浓度范围: {df_qc2['Y染色体浓度'].min():.3f}-{df_qc2['Y染色体浓度'].max():.3f}%
- IVF妊娠比例: {(df_qc2['IVF妊娠_编码'] == 'Y').sum() / len(df_qc2) * 100:.1f}%

特殊样本统计:
- BMI极端值 (<18.5或≥30): {len(extreme_bmi) if 'extreme_bmi' in locals() and len(extreme_bmi) > 0 else 0}个
- 高龄孕妇 (≥35岁): {len(elderly_pregnant)}个 ({len(elderly_pregnant)/len(df_qc2)*100:.1f}%)
- 高风险妊娠: {(df_qc2['妊娠复杂程度'] == '高风险').sum()}个 ({(df_qc2['妊娠复杂程度'] == '高风险').sum()/len(df_qc2)*100:.1f}%)
- 中风险妊娠: {(df_qc2['妊娠复杂程度'] == '中风险').sum()}个 ({(df_qc2['妊娠复杂程度'] == '中风险').sum()/len(df_qc2)*100:.1f}%)
- 低风险妊娠: {(df_qc2['妊娠复杂程度'] == '低风险').sum()}个 ({(df_qc2['妊娠复杂程度'] == '低风险').sum()/len(df_qc2)*100:.1f}%)

数据完整性:
- 总体数据完整率: {(1 - df_modeling.isnull().sum().sum() / (len(df_modeling) * len(df_modeling.columns))) * 100:.1f}%
"""
        
        with open('数据处理质量报告_最终版.txt', 'w', encoding='utf-8') as f:
            f.write(quality_report)
        
        log_messages.append("数据处理成功完成！")
        log_messages.append(quality_report)
        
        return True, log_messages, df_qc2, df_modeling
        
    except Exception as e:
        log_messages.append(f"处理过程中出现错误: {e}")
        import traceback
        log_messages.append(traceback.format_exc())
        return False, log_messages, None, None

if __name__ == "__main__":
    success, messages, final_data, modeling_data = process_complete_data_final()
    
    # 保存处理日志
    with open("数据处理日志_最终版.txt", "w", encoding="utf-8") as f:
        for msg in messages:
            f.write(str(msg) + "\n")
    
    if success:
        print("✅ 数据处理成功完成！")
        print("\n📁 生成的文件:")
        print("   - 完整处理数据_最终版.csv")
        print("   - 建模核心数据_最终版.csv") 
        print("   - BMI极端值样本表_最终版.xlsx")
        print("   - 高龄孕妇样本表_最终版.xlsx")
        print("   - 数据处理质量报告_最终版.txt")
        print("   - 数据处理日志_最终版.txt")
        print(f"\n📊 处理结果: 最终获得 {len(final_data)} 个建模样本")
    else:
        print("❌ 数据处理失败，请查看日志文件")
        print("查看文件: 数据处理日志_最终版.txt")

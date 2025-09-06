"""
问题3模型性能评估与敏感性分析框架
从建模专家视角进行全面的模型评估、敏感性分析和稳定性测试
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.svm import SVR, SVC
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, 
                           accuracy_score, precision_score, recall_score, f1_score,
                           roc_auc_score, confusion_matrix, classification_report)
from sklearn.feature_selection import SelectKBest, f_regression, f_classif
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class ModelEvaluationFramework:
    """模型评估框架"""
    
    def __init__(self, data_file='problem3_data_standardized.csv'):
        """初始化评估框架"""
        self.data = pd.read_csv(data_file)
        self.results = {}
        self.sensitivity_results = {}
        
    def prepare_data(self):
        """数据预处理和特征工程"""
        print("=== 数据预处理与特征工程 ===")
        
        # 选择建模特征
        feature_cols = [
            '年龄', '身高', '体重', 'BMI', '检测孕周_连续',
            'X染色体浓度', 'GC含量', '测序比例', '孕产史复杂度', 'IVF妊娠方式_标准'
        ]
        
        # 目标变量（多个建模任务）
        self.targets = {
            'Y染色体浓度预测': 'Y染色体浓度',  # 回归任务
            '高风险妊娠分类': None,  # 分类任务（需要构建）
            '最佳检测时点': None   # 分类任务（需要构建）
        }
        
        # 构建特征矩阵
        self.X = self.data[feature_cols].copy()
        
        # 处理缺失值
        self.X = self.X.fillna(self.X.median())
        
        # 构建目标变量
        self.y_regression = self.data['Y染色体浓度'].copy()
        
        # 构建高风险妊娠标签（基于多因素）
        self.y_high_risk = self._create_high_risk_labels()
        
        # 构建最佳检测时点标签
        self.y_optimal_time = self._create_optimal_time_labels()
        
        print(f"特征维度: {self.X.shape}")
        print(f"回归目标范围: [{self.y_regression.min():.4f}, {self.y_regression.max():.4f}]")
        print(f"高风险样本比例: {self.y_high_risk.mean():.3f}")
        print("最佳检测时点分布:")
        print(self.y_optimal_time.value_counts().sort_index())
        
        return self.X, self.y_regression, self.y_high_risk, self.y_optimal_time
    
    def _create_high_risk_labels(self):
        """创建高风险妊娠标签"""
        # 基于多因素定义高风险：年龄>35, BMI>35, 孕产史复杂度>1, IVF=1
        risk_factors = (
            (self.data['年龄'] > 35).astype(int) +
            (self.data['BMI'] > 35).astype(int) +
            (self.data['孕产史复杂度'] > 1).astype(int) +
            (self.data['IVF妊娠方式_标准'] == 1).astype(int)
        )
        # 2个或以上风险因素定义为高风险
        return (risk_factors >= 2).astype(int)
    
    def _create_optimal_time_labels(self):
        """创建最佳检测时点标签"""
        # 基于孕周分组
        weeks = self.data['检测孕周_连续']
        labels = pd.cut(weeks, 
                       bins=[10, 12, 16, 20, 25], 
                       labels=['早期', '中早期', '中期', '中晚期'])
        return labels
    
    def evaluate_regression_models(self):
        """评估回归模型"""
        print("\n=== 回归模型评估 (Y染色体浓度预测) ===")
        
        # 数据分割
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y_regression, test_size=0.2, random_state=42
        )
        
        # 特征标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 模型定义
        regression_models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=0.01),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'SVR': SVR(kernel='rbf', C=1.0),
            'MLP': MLPRegressor(hidden_layer_sizes=(50, 25), max_iter=500, random_state=42)
        }
        
        regression_results = {}
        
        for name, model in regression_models.items():
            print(f"\n{name} 评估:")
            
            # 使用标准化数据训练线性模型，原始数据训练树模型
            if name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression', 'SVR', 'MLP']:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                # 交叉验证
                cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='neg_mean_squared_error')
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='neg_mean_squared_error')
            
            # 计算评估指标
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            cv_rmse = np.sqrt(-cv_scores.mean())
            cv_std = np.sqrt(cv_scores.std())
            
            # 计算相对误差
            mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
            
            metrics = {
                'MAE': mae,
                'RMSE': rmse,
                'R2': r2,
                'MAPE': mape,
                'CV_RMSE': cv_rmse,
                'CV_STD': cv_std,
                'predictions': y_pred,
                'actuals': y_test
            }
            
            regression_results[name] = metrics
            
            print(f"  MAE: {mae:.6f}")
            print(f"  RMSE: {rmse:.6f}")
            print(f"  R2: {r2:.4f}")
            print(f"  MAPE: {mape:.2f}%")
            print(f"  CV RMSE: {cv_rmse:.6f} +- {cv_std:.6f}")
        
        self.results['regression'] = regression_results
        return regression_results
    
    def evaluate_classification_models(self):
        """评估分类模型"""
        print("\n=== 分类模型评估 (高风险妊娠预测) ===")
        
        # 数据分割（分层抽样）
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y_high_risk, test_size=0.2, random_state=42, stratify=self.y_high_risk
        )
        
        # 特征标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 模型定义
        classification_models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(kernel='rbf', probability=True, random_state=42),
            'MLP': MLPClassifier(hidden_layer_sizes=(50, 25), max_iter=500, random_state=42)
        }
        
        classification_results = {}
        
        for name, model in classification_models.items():
            print(f"\n{name} 评估:")
            
            # 选择数据
            if name in ['Logistic Regression', 'SVM', 'MLP']:
                X_tr, X_te = X_train_scaled, X_test_scaled
            else:
                X_tr, X_te = X_train, X_test
            
            # 训练模型
            model.fit(X_tr, y_train)
            y_pred = model.predict(X_te)
            y_pred_proba = model.predict_proba(X_te)[:, 1] if hasattr(model, 'predict_proba') else y_pred
            
            # 计算评估指标
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='binary')
            recall = recall_score(y_test, y_pred, average='binary')
            f1 = f1_score(y_test, y_pred, average='binary')
            
            try:
                auc = roc_auc_score(y_test, y_pred_proba)
            except:
                auc = 0.5
            
            # 交叉验证
            cv_scores = cross_val_score(model, X_tr, y_train, cv=5, scoring='f1')
            
            metrics = {
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1': f1,
                'AUC': auc,
                'CV_F1': cv_scores.mean(),
                'CV_STD': cv_scores.std(),
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'actuals': y_test
            }
            
            classification_results[name] = metrics
            
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            print(f"  AUC: {auc:.4f}")
            print(f"  CV F1: {cv_scores.mean():.4f} +- {cv_scores.std():.4f}")
        
        self.results['classification'] = classification_results
        return classification_results
    
    def sensitivity_analysis(self):
        """敏感性分析"""
        print("\n=== 敏感性分析 ===")
        
        # 选择最佳回归模型进行敏感性分析
        best_reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
        best_clf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # 基线性能
        X_train, X_test, y_reg_train, y_reg_test = train_test_split(
            self.X, self.y_regression, test_size=0.2, random_state=42
        )
        _, _, y_clf_train, y_clf_test = train_test_split(
            self.X, self.y_high_risk, test_size=0.2, random_state=42, stratify=self.y_high_risk
        )
        
        # 基线性能
        best_reg_model.fit(X_train, y_reg_train)
        best_clf_model.fit(X_train, y_clf_train)
        
        baseline_reg_rmse = np.sqrt(mean_squared_error(y_reg_test, best_reg_model.predict(X_test)))
        baseline_clf_f1 = f1_score(y_clf_test, best_clf_model.predict(X_test))
        
        print(f"基线回归RMSE: {baseline_reg_rmse:.6f}")
        print(f"基线分类F1: {baseline_clf_f1:.4f}")
        
        sensitivity_results = {
            'feature_importance': {},
            'noise_sensitivity': {},
            'sample_size_sensitivity': {},
            'parameter_sensitivity': {}
        }
        
        # 1. 特征重要性分析
        print("\n1. 特征重要性分析:")
        reg_importance = best_reg_model.feature_importances_
        clf_importance = best_clf_model.feature_importances_
        
        feature_names = self.X.columns
        for i, feature in enumerate(feature_names):
            print(f"  {feature}: 回归重要性={reg_importance[i]:.4f}, 分类重要性={clf_importance[i]:.4f}")
        
        sensitivity_results['feature_importance'] = {
            'regression': dict(zip(feature_names, reg_importance)),
            'classification': dict(zip(feature_names, clf_importance))
        }
        
        # 2. 噪声敏感性测试
        print("\n2. 噪声敏感性测试:")
        noise_levels = [0.01, 0.05, 0.1, 0.2, 0.3]
        noise_results = {'regression': [], 'classification': []}
        
        for noise_level in noise_levels:
            # 添加噪声
            X_noisy = X_train + np.random.normal(0, noise_level * X_train.std(), X_train.shape)
            
            # 重新训练模型
            reg_model_noisy = RandomForestRegressor(n_estimators=100, random_state=42)
            clf_model_noisy = RandomForestClassifier(n_estimators=100, random_state=42)
            
            reg_model_noisy.fit(X_noisy, y_reg_train)
            clf_model_noisy.fit(X_noisy, y_clf_train)
            
            # 评估性能
            reg_rmse = np.sqrt(mean_squared_error(y_reg_test, reg_model_noisy.predict(X_test)))
            clf_f1 = f1_score(y_clf_test, clf_model_noisy.predict(X_test))
            
            reg_degradation = (reg_rmse - baseline_reg_rmse) / baseline_reg_rmse * 100
            clf_degradation = (baseline_clf_f1 - clf_f1) / baseline_clf_f1 * 100
            
            noise_results['regression'].append(reg_degradation)
            noise_results['classification'].append(clf_degradation)
            
            print(f"  噪声水平{noise_level}: 回归性能下降{reg_degradation:.2f}%, 分类性能下降{clf_degradation:.2f}%")
        
        sensitivity_results['noise_sensitivity'] = noise_results
        
        # 3. 样本量敏感性测试
        print("\n3. 样本量敏感性测试:")
        sample_ratios = [0.1, 0.3, 0.5, 0.7, 0.9]
        sample_results = {'regression': [], 'classification': []}
        
        for ratio in sample_ratios:
            n_samples = int(len(X_train) * ratio)
            indices = np.random.choice(len(X_train), n_samples, replace=False)
            
            X_sub = X_train.iloc[indices]
            y_reg_sub = y_reg_train.iloc[indices]
            y_clf_sub = y_clf_train.iloc[indices]
            
            # 训练模型
            reg_model_sub = RandomForestRegressor(n_estimators=100, random_state=42)
            clf_model_sub = RandomForestClassifier(n_estimators=100, random_state=42)
            
            reg_model_sub.fit(X_sub, y_reg_sub)
            clf_model_sub.fit(X_sub, y_clf_sub)
            
            # 评估性能
            reg_rmse = np.sqrt(mean_squared_error(y_reg_test, reg_model_sub.predict(X_test)))
            clf_f1 = f1_score(y_clf_test, clf_model_sub.predict(X_test))
            
            sample_results['regression'].append(reg_rmse)
            sample_results['classification'].append(clf_f1)
            
            print(f"  样本比例{ratio}: 回归RMSE={reg_rmse:.6f}, 分类F1={clf_f1:.4f}")
        
        sensitivity_results['sample_size_sensitivity'] = sample_results
        
        self.sensitivity_results = sensitivity_results
        return sensitivity_results
    
    def stability_test(self):
        """稳定性测试"""
        print("\n=== 模型稳定性测试 ===")
        
        # 不同随机种子的性能变化
        random_seeds = [42, 123, 456, 789, 999]
        stability_results = {
            'regression': {'rmse': [], 'r2': []},
            'classification': {'f1': [], 'auc': []}
        }
        
        for seed in random_seeds:
            # 数据分割
            X_train, X_test, y_reg_train, y_reg_test = train_test_split(
                self.X, self.y_regression, test_size=0.2, random_state=seed
            )
            _, _, y_clf_train, y_clf_test = train_test_split(
                self.X, self.y_high_risk, test_size=0.2, random_state=seed, stratify=self.y_high_risk
            )
            
            # 训练模型
            reg_model = RandomForestRegressor(n_estimators=100, random_state=seed)
            clf_model = RandomForestClassifier(n_estimators=100, random_state=seed)
            
            reg_model.fit(X_train, y_reg_train)
            clf_model.fit(X_train, y_clf_train)
            
            # 评估
            reg_pred = reg_model.predict(X_test)
            clf_pred = clf_model.predict(X_test)
            clf_proba = clf_model.predict_proba(X_test)[:, 1]
            
            rmse = np.sqrt(mean_squared_error(y_reg_test, reg_pred))
            r2 = r2_score(y_reg_test, reg_pred)
            f1 = f1_score(y_clf_test, clf_pred)
            auc = roc_auc_score(y_clf_test, clf_proba)
            
            stability_results['regression']['rmse'].append(rmse)
            stability_results['regression']['r2'].append(r2)
            stability_results['classification']['f1'].append(f1)
            stability_results['classification']['auc'].append(auc)
        
        # 计算稳定性指标
        print("稳定性统计:")
        for task in ['regression', 'classification']:
            for metric, values in stability_results[task].items():
                mean_val = np.mean(values)
                std_val = np.std(values)
                cv = std_val / mean_val if mean_val != 0 else 0
                print(f"  {task} {metric.upper()}: {mean_val:.4f} +- {std_val:.4f} (CV: {cv:.4f})")
        
        return stability_results
    
    def generate_recommendations(self):
        """生成模型改进和风险控制建议"""
        print("\n=== 模型改进和风险控制建议 ===")
        
        recommendations = {
            'model_selection': [],
            'feature_engineering': [],
            'risk_control': [],
            'deployment': []
        }
        
        # 基于结果生成建议
        if hasattr(self, 'results') and 'regression' in self.results:
            best_reg_model = min(self.results['regression'].items(), 
                                key=lambda x: x[1]['RMSE'])
            print(f"1. 回归任务最佳模型: {best_reg_model[0]} (RMSE: {best_reg_model[1]['RMSE']:.6f})")
            recommendations['model_selection'].append(f"回归任务推荐使用{best_reg_model[0]}")
        
        if hasattr(self, 'results') and 'classification' in self.results:
            best_clf_model = max(self.results['classification'].items(), 
                               key=lambda x: x[1]['F1'])
            print(f"2. 分类任务最佳模型: {best_clf_model[0]} (F1: {best_clf_model[1]['F1']:.4f})")
            recommendations['model_selection'].append(f"分类任务推荐使用{best_clf_model[0]}")
        
        # 特征工程建议
        if hasattr(self, 'sensitivity_results') and 'feature_importance' in self.sensitivity_results:
            reg_importance = self.sensitivity_results['feature_importance']['regression']
            top_features = sorted(reg_importance.items(), key=lambda x: x[1], reverse=True)[:3]
            print(f"3. 关键特征: {[f[0] for f in top_features]}")
            recommendations['feature_engineering'].append(f"重点关注特征: {', '.join([f[0] for f in top_features])}")
        
        # 风险控制建议
        recommendations['risk_control'].extend([
            "建立模型性能监控机制，定期评估预测准确性",
            "设置预测置信区间，对低置信度预测进行人工复核",
            "建立异常检测机制，识别超出训练分布的样本",
            "定期使用新数据重新训练模型，保持模型时效性"
        ])
        
        # 部署建议
        recommendations['deployment'].extend([
            "建立A/B测试框架，逐步部署新模型",
            "设置模型回滚机制，确保系统稳定性",
            "建立预测结果的可解释性报告",
            "制定模型更新的标准操作流程"
        ])
        
        print("\n具体建议:")
        for category, items in recommendations.items():
            print(f"\n{category.replace('_', ' ').title()}:")
            for item in items:
                print(f"  - {item}")
        
        return recommendations
    
    def create_evaluation_report(self):
        """创建评估报告"""
        print("\n=== 生成评估报告 ===")
        
        # 创建可视化
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('模型性能评估报告', fontsize=16)
        
        # 1. 回归模型性能对比
        if hasattr(self, 'results') and 'regression' in self.results:
            models = list(self.results['regression'].keys())
            rmse_values = [self.results['regression'][m]['RMSE'] for m in models]
            r2_values = [self.results['regression'][m]['R²'] for m in models]
            
            axes[0, 0].bar(models, rmse_values)
            axes[0, 0].set_title('回归模型RMSE对比')
            axes[0, 0].set_ylabel('RMSE')
            axes[0, 0].tick_params(axis='x', rotation=45)
            
            axes[0, 1].bar(models, r2_values)
            axes[0, 1].set_title('回归模型R2对比')
            axes[0, 1].set_ylabel('R2')
            axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 2. 分类模型性能对比
        if hasattr(self, 'results') and 'classification' in self.results:
            models = list(self.results['classification'].keys())
            f1_values = [self.results['classification'][m]['F1'] for m in models]
            auc_values = [self.results['classification'][m]['AUC'] for m in models]
            
            axes[0, 2].bar(models, f1_values)
            axes[0, 2].set_title('分类模型F1对比')
            axes[0, 2].set_ylabel('F1 Score')
            axes[0, 2].tick_params(axis='x', rotation=45)
            
            axes[1, 0].bar(models, auc_values)
            axes[1, 0].set_title('分类模型AUC对比')
            axes[1, 0].set_ylabel('AUC')
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 3. 特征重要性
        if hasattr(self, 'sensitivity_results') and 'feature_importance' in self.sensitivity_results:
            feature_importance = self.sensitivity_results['feature_importance']['regression']
            features = list(feature_importance.keys())
            importance = list(feature_importance.values())
            
            axes[1, 1].barh(features, importance)
            axes[1, 1].set_title('特征重要性 (回归)')
            axes[1, 1].set_xlabel('重要性')
        
        # 4. 敏感性分析
        if hasattr(self, 'sensitivity_results') and 'noise_sensitivity' in self.sensitivity_results:
            noise_levels = [0.01, 0.05, 0.1, 0.2, 0.3]
            reg_degradation = self.sensitivity_results['noise_sensitivity']['regression']
            
            axes[1, 2].plot(noise_levels, reg_degradation, 'o-', label='回归性能下降')
            axes[1, 2].set_title('噪声敏感性分析')
            axes[1, 2].set_xlabel('噪声水平')
            axes[1, 2].set_ylabel('性能下降率 (%)')
            axes[1, 2].legend()
        
        plt.tight_layout()
        plt.savefig('model_evaluation_report.png', dpi=300, bbox_inches='tight')
        print("评估报告已保存: model_evaluation_report.png")
        
        return fig

def main():
    """主函数"""
    print("开始模型性能评估与敏感性分析...")
    
    # 初始化评估框架
    evaluator = ModelEvaluationFramework()
    
    # 数据预处理
    X, y_reg, y_clf, y_time = evaluator.prepare_data()
    
    # 模型评估
    reg_results = evaluator.evaluate_regression_models()
    clf_results = evaluator.evaluate_classification_models()
    
    # 敏感性分析
    sensitivity_results = evaluator.sensitivity_analysis()
    
    # 稳定性测试
    stability_results = evaluator.stability_test()
    
    # 生成建议
    recommendations = evaluator.generate_recommendations()
    
    # 创建评估报告
    evaluator.create_evaluation_report()
    
    print("\n=== 模型评估完成 ===")
    print("详细结果已保存到相应文件中")

if __name__ == "__main__":
    main()

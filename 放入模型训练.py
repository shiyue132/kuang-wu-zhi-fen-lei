import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
import os
import warnings

warnings.filterwarnings("ignore")

# 定义数据路径
BASE_DIR = r'D:\yyklwj\PycharmProjects\bigdata_ai40\jiqixuexi\矿物质分类\file_data'
methods = ['缺失值删除填充', '平均值填充', '中位数填充', '众数填充', '线性回归填充', '随机森林填充']

# 定义模型 (重点：加入了 class_weight='balanced' 来修正类别不平衡！)
models = {
    "LR": LogisticRegression(max_iter=1000, penalty=None, solver='lbfgs', class_weight='balanced'),
    "RF": RandomForestClassifier(bootstrap=False, max_depth=20, max_features='log2', min_samples_leaf=1,
                                 min_samples_split=2, n_estimators=50, random_state=487, class_weight='balanced'),
    "SVM": SVC(C=1, coef0=0.1, degree=4, gamma=0.5, kernel='poly', probability=True, random_state=100, class_weight='balanced'),
    "GNB": GaussianNB(),
    "AdaBoost": AdaBoostClassifier(algorithm='SAMME', base_estimator=DecisionTreeClassifier(max_depth=2),
                                   n_estimators=200, learning_rate=1.0, random_state=0),
    "XGBoost": xgb.XGBClassifier(learning_rate=0.05, n_estimators=200, num_class=4, max_depth=7, min_child_weight=1,
                                 gamma=0, subsample=0.6, colsample_bytree=0.8, objective='multi:softmax', seed=0)
}
# 需要标准化的模型
models_need_scaling = ["LR", "SVM"]

results = []

# 开始循环
for method in methods:
    print(f"正在处理: {method}")
    train_path = os.path.join(BASE_DIR, f"训练数据_{method}.csv")
    test_path = os.path.join(BASE_DIR, f"测试数据_{method}.csv")

    # 检查文件是否存在
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"错误：找不到 {method} 的文件，跳过。")
        continue

    train_df = pd.read_csv(train_path, encoding='utf-8-sig')
    test_df = pd.read_csv(test_path, encoding='utf-8-sig')

    # 如果存在自动生成的索引列，先删掉（防止干扰模型）
    if 'Unnamed: 0' in train_df.columns:
        train_df = train_df.drop(columns=['Unnamed: 0'])
    if 'Unnamed: 0' in test_df.columns:
        test_df = test_df.drop(columns=['Unnamed: 0'])

    X_train = train_df.drop('矿物类型', axis=1)
    y_train = train_df['矿物类型']
    X_test = test_df.drop('矿物类型', axis=1)
    y_test = test_df['矿物类型']

    # 处理特征列可能存在的不一致（如果有的话，稍微对齐一下）
    # 对LR和SVM进行标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    for model_name, model in models.items():
        try:
            if model_name in models_need_scaling:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

            results.append({
                "填充方法": method,
                "模型": model_name,
                "准确率": acc,
                "精确率": prec,
                "召回率": rec,
                "F1": f1
            })
            print(f"  {model_name} 完成")
        except Exception as e:
            print(f"  {model_name} 报错: {e}")

# 保存结果
result_df = pd.DataFrame(results)
output_path = os.path.join(BASE_DIR, '36种组合模型评估结果.xlsx')
result_df.to_excel(output_path, index=False)
print(f"全部分析完成，结果已保存至 {output_path}")



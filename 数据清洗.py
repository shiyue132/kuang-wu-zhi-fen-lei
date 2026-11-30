import pandas as pd
import matplotlib.pyplot as plt
# import file_data

data = pd.read_excel("D:\\yyklwj\\PycharmProjects\\bigdata_ai40\\jiqixuexi\\矿物数据.xls")
data = data[data['矿物类型'] != 'E'] #删除特殊的类别E。整个数据集中只存在1个E数据。
null_num = data.isnull()
# .isnull()会返回一个相同形状的DataFrame,但其中的元素是布尔值(True或False)。
# 如果原始DataFrame中的某个位置是缺失值（通常是NaN，即"Not aNumber”)，
# 则对应位置在返回的DataFrame中会被标记为True;否则，标记为False。
# 讲注:还有空白处也是nan，isnull未包含空白处。
null_total = null_num.sum() #检测每列中的缺失值

X_whole = data.drop('矿物类型',axis=1).drop('序号',axis=1)#获取全部特征数据
y_whole = data.矿物类型

label_dict = {"A":0,"B":1,"C":2,"D":3} #将数据中的中文标签转换为字符
encoded_labels = [label_dict[label] for label in y_whole]
y_whole = pd.Series(encoded_labels,name='矿物类型')  # 將列表转换为Pandas Series

# 数据中存在大量字符串数值、\、空格等异常数据。字符串数值直接转换为fLoat，\和空格转换为nan
for column_name in X_whole.columns:
    X_whole[column_name] = pd.to_numeric(X_whole[column_name],errors='coerce')

# ========== 继续：缺失值处理 ==========
# 用每列的均值填充缺失值（NaN）
X_whole_filled = X_whole.fillna(X_whole.mean())
print("填充缺失值后的特征形状：", X_whole_filled.shape)

# ========== 划分训练集和测试集 ==========
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X_whole_filled, y_whole, test_size=0.3, random_state=42, stratify=y_whole
)
print(f"训练集样本数：{X_train.shape[0]}，测试集样本数：{X_test.shape[0]}")

# ========== 归一化（Min-Max缩放）==========
from sklearn.preprocessing import MinMaxScaler
scaler_minmax = MinMaxScaler()
X_train_minmax = scaler_minmax.fit_transform(X_train)   # 拟合+转换训练集
X_test_minmax = scaler_minmax.transform(X_test)         # 仅转换测试集

# 将结果转为DataFrame以便查看（列名保留）
X_train_minmax_df = pd.DataFrame(X_train_minmax, columns=X_train.columns, index=X_train.index)
X_test_minmax_df = pd.DataFrame(X_test_minmax, columns=X_test.columns, index=X_test.index)

print("\n归一化后的训练集（前5行）：\n", X_train_minmax_df.head())

# ========== 标准化（Z-score缩放）==========
from sklearn.preprocessing import StandardScaler
scaler_std = StandardScaler()
X_train_std = scaler_std.fit_transform(X_train)
X_test_std = scaler_std.transform(X_test)

X_train_std_df = pd.DataFrame(X_train_std, columns=X_train.columns, index=X_train.index)
X_test_std_df = pd.DataFrame(X_test_std, columns=X_test.columns, index=X_test.index)

print("\n标准化后的训练集（前5行）：\n", X_train_std_df.head())


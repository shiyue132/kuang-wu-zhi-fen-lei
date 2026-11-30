import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

'''此文档用不同的算法实现缺失数据的填充，算法使用到
1、CCA(Complete Case Analysis)只考虑包含完整数据的行
2、平均值、
3、中位数、
4、众数、
5、线性回归
6、随机森林'''

# 定义保存的地址
SAVE_DIR = r'D:\yyklwj\PycharmProjects\bigdata_ai40\jiqixuexi\矿物质分类\file_data'
os.makedirs(SAVE_DIR, exist_ok=True)


#   1.考虑包含完整行的数据
def cca_train_fill(train_data, train_label):
    data = pd.concat([train_data, train_label], axis=1)
    data = data.reset_index(drop=True)
    df_filled = data.dropna()
    return df_filled.drop('矿物类型', axis=1), df_filled.矿物类型


def cca_test_fill(train_data, train_label, test_data, test_label):
    data = pd.concat([test_data, test_label], axis=1)
    data = data.reset_index(drop=True)
    df_filled = data.dropna()
    return df_filled.drop('矿物类型', axis=1), df_filled.矿物类型


#   2.平均值填充
def mean_train_fill(train_data, train_label):
    data = pd.concat([train_data, train_label], axis=1).reset_index(drop=True)
    filled_groups = []
    for cls in [0, 1, 2, 3]:
        group = data[data['矿物类型'] == cls]
        group_filled = group.fillna(group.mean())
        filled_groups.append(group_filled)
    df_filled = pd.concat(filled_groups).reset_index(drop=True)
    return df_filled.drop('矿物类型', axis=1), df_filled['矿物类型']


def mean_test_fill(train_data, train_label, test_data, test_label):
    train_all = pd.concat([train_data, train_label], axis=1).reset_index(drop=True)
    test_all = pd.concat([test_data, test_label], axis=1).reset_index(drop=True)
    filled_groups = []
    for cls in [0, 1, 2, 3]:
        train_group = train_all[train_all['矿物类型'] == cls]
        test_group = test_all[test_all['矿物类型'] == cls]
        if not test_group.empty:
            test_filled = test_group.fillna(train_group.mean())
            filled_groups.append(test_filled)
    df_filled = pd.concat(filled_groups).reset_index(drop=True)
    return df_filled.drop('矿物类型', axis=1), df_filled['矿物类型']


#   3.中位数填充
def median_train_fill(train_data, train_label):
    data = pd.concat([train_data, train_label], axis=1).reset_index(drop=True)
    filled_groups = []
    for cls in [0, 1, 2, 3]:
        group = data[data['矿物类型'] == cls]
        group_filled = group.fillna(group.median())
        filled_groups.append(group_filled)
    df_filled = pd.concat(filled_groups).reset_index(drop=True)
    return df_filled.drop('矿物类型', axis=1), df_filled['矿物类型']


def median_test_fill(train_data, train_label, test_data, test_label):
    train_all = pd.concat([train_data, train_label], axis=1).reset_index(drop=True)
    test_all = pd.concat([test_data, test_label], axis=1).reset_index(drop=True)
    filled_groups = []
    for cls in [0, 1, 2, 3]:
        train_group = train_all[train_all['矿物类型'] == cls]
        test_group = test_all[test_all['矿物类型'] == cls]
        if not test_group.empty:
            test_filled = test_group.fillna(train_group.median())
            filled_groups.append(test_filled)
    df_filled = pd.concat(filled_groups).reset_index(drop=True)
    return df_filled.drop('矿物类型', axis=1), df_filled['矿物类型']


#   4.使用众数的方法对数据进行填充
def mode_method(data):
    fill_values = data.apply(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else None)
    a = data.mode()
    return data.fillna(fill_values)


def mode_train_fill(train_data, train_label):
    data = pd.concat([train_data, train_label], axis=1)
    data = data.reset_index(drop=True)
    A = data[data['矿物类型'] == 0]
    B = data[data['矿物类型'] == 1]
    C = data[data['矿物类型'] == 2]
    D = data[data['矿物类型'] == 3]

    A = mode_method(A)
    B = mode_method(B)
    C = mode_method(C)
    D = mode_method(D)

    df_filled = pd.concat([A, B, C, D])
    df_filled = df_filled.reset_index(drop=True)
    return df_filled.drop('矿物类型', axis=1), df_filled.矿物类型


def mode_test_method(train_data, test_data):
    fill_values = train_data.apply(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else None)
    return test_data.fillna(fill_values)


def mode_test_fill(train_data, train_label, test_data, test_label):
    train_data_all = pd.concat([train_data, train_label], axis=1)
    train_data_all = train_data_all.reset_index(drop=True)
    test_data_all = pd.concat([test_data, test_label], axis=1)
    test_data_all = test_data_all.reset_index(drop=True)

    A_train = train_data_all[train_data_all['矿物类型'] == 0]
    B_train = train_data_all[train_data_all['矿物类型'] == 1]
    C_train = train_data_all[train_data_all['矿物类型'] == 2]
    D_train = train_data_all[train_data_all['矿物类型'] == 3]

    A_test = test_data_all[test_data_all['矿物类型'] == 0]
    B_test = test_data_all[test_data_all['矿物类型'] == 1]
    C_test = test_data_all[test_data_all['矿物类型'] == 2]
    D_test = test_data_all[test_data_all['矿物类型'] == 3]

    A = mode_test_method(A_train, A_test)
    B = mode_test_method(B_train, B_test)
    C = mode_test_method(C_train, C_test)
    D = mode_test_method(D_train, D_test)

    df_filled = pd.concat([A, B, C, D])
    df_filled = df_filled.reset_index(drop=True)
    return df_filled.drop('矿物类型', axis=1), df_filled.矿物类型


# ============================================
# 5、线性回归算法实现训练数据集、测试数据集的填充
# ============================================
def lr_train_fill(train_data, train_label):
    train_data_all = pd.concat([train_data, train_label], axis=1)
    train_data_all = train_data_all.reset_index(drop=True)
    train_data_X = train_data_all.drop('矿物类型', axis=1)

    # 兜底：先用均值填充第一列缺失值，以便模型开始迭代
    null_cnt = train_data_X.isnull().sum()
    if null_cnt.sum() > 0:
        first_null_col = null_cnt[null_cnt > 0].index[0]
        train_data_X[first_null_col].fillna(train_data_X[first_null_col].mean(), inplace=True)

    null_num = train_data_X.isnull().sum()
    null_num_sorted = null_num.sort_values(ascending=True)

    filling_feature = []
    for i in null_num_sorted.index:
        filling_feature.append(i)
        if null_num_sorted[i] != 0:
            X = train_data_X[filling_feature].drop(i, axis=1)
            y = train_data_X[i]

            # 获取空数据对应行号
            row_numbers_mg_null = train_data_X[train_data_X[i].isnull()].index.tolist()

            # 使用 .loc 根据索引提取，并确保训练集中没有缺失值
            X_train = X.loc[~X.index.isin(row_numbers_mg_null)].dropna()
            y_train = y.loc[~y.index.isin(row_numbers_mg_null)]

            X_test = X.loc[row_numbers_mg_null]  # 注意此处的索引是标签

            regr = LinearRegression()
            regr.fit(X_train, y_train)
            y_pred = regr.predict(X_test)

            y_pred = [max(0, val) for val in y_pred]  # 强制将负值变为0
            train_data_X.loc[row_numbers_mg_null, i] = y_pred
            print(f'完成训练数据集中的 {i} 列数据的填充')
    return train_data_X, train_data_all.矿物类型


def lr_test_fill(train_data, train_label, test_data, test_label):
    train_data_all = pd.concat([train_data, train_label], axis=1).reset_index(drop=True)
    test_data_all = pd.concat([test_data, test_label], axis=1).reset_index(drop=True)

    train_data_X = train_data_all.drop('矿物类型', axis=1)
    test_data_X = test_data_all.drop('矿物类型', axis=1)

    # 兜底：先用均值填充第一列缺失值，防止报错
    if train_data_X.isnull().sum().sum() > 0:
        first_null_col_train = train_data_X.isnull().sum()[train_data_X.isnull().sum() > 0].index[0]
        train_data_X[first_null_col_train].fillna(train_data_X[first_null_col_train].mean(), inplace=True)
    if test_data_X.isnull().sum().sum() > 0:
        first_null_col_test = test_data_X.isnull().sum()[test_data_X.isnull().sum() > 0].index[0]
        test_data_X[first_null_col_test].fillna(test_data_X[first_null_col_test].mean(), inplace=True)

    null_num_sorted = test_data_X.isnull().sum().sort_values(ascending=True)
    filling_feature = []

    for i in null_num_sorted.index:
        filling_feature.append(i)
        if null_num_sorted[i] != 0:
            # 提取当前遍历到的特征（这些特征应该是干净的）
            X_train_temp = train_data_X[filling_feature].drop(i, axis=1)
            y_train_temp = train_data_X[i]
            X_test_temp = test_data_X[filling_feature].drop(i, axis=1)

            # 核心修复：使用联合掩码，确保 X_train 和 y_train 的索引完全对齐且无缺失
            valid_idx = X_train_temp.notna().all(axis=1) & y_train_temp.notna()
            X_train = X_train_temp.loc[valid_idx]
            y_train = y_train_temp.loc[valid_idx]

            # 获取空数据对应行号
            row_numbers_mg_null = test_data_X[test_data_X[i].isnull()].index.tolist()
            X_test = X_test_temp.loc[row_numbers_mg_null]

            regr = LinearRegression()
            regr.fit(X_train, y_train)
            y_pred = regr.predict(X_test)

            y_pred = [max(0, val) for val in y_pred]
            test_data_X.loc[row_numbers_mg_null, i] = y_pred
            print(f'完成测试数据集中的 {i} 列数据的填充')
    return test_data_X, test_data_all.矿物类型

# ============================================
# 6、随机森林算法实现训练数据集、测试数据集的填充
# ============================================
def rf_train_fill(train_data, train_label):
    train_data_all = pd.concat([train_data, train_label], axis=1).reset_index(drop=True)
    train_data_X = train_data_all.drop('矿物类型', axis=1)

    # 兜底：用均值先填充第一列防止报错
    null_cnt = train_data_X.isnull().sum()
    if null_cnt.sum() > 0:
        first_null_col = null_cnt[null_cnt > 0].index[0]
        train_data_X[first_null_col].fillna(train_data_X[first_null_col].mean(), inplace=True)

    null_num_sorted = train_data_X.isnull().sum().sort_values(ascending=True)
    filling_feature = []

    for i in null_num_sorted.index:
        filling_feature.append(i)
        if null_num_sorted[i] != 0:
            X = train_data_X[filling_feature].drop(i, axis=1)
            y = train_data_X[i]

            row_numbers_mg_null = train_data_X[train_data_X[i].isnull()].index.tolist()
            X_train = X.loc[~X.index.isin(row_numbers_mg_null)].dropna()
            y_train = y.loc[~y.index.isin(row_numbers_mg_null)]
            X_test = X.loc[row_numbers_mg_null]

            regr = RandomForestRegressor(n_estimators=100, random_state=42)
            regr.fit(X_train, y_train)
            y_pred = regr.predict(X_test)

            train_data_X.loc[row_numbers_mg_null, i] = y_pred
            print(f'完成训练数据集中的 {i} 列数据的填充 (随机森林)')
    return train_data_X, train_data_all.矿物类型


def rf_test_fill(train_data, train_label, test_data, test_label):
    train_data_all = pd.concat([train_data, train_label], axis=1).reset_index(drop=True)
    test_data_all = pd.concat([test_data, test_label], axis=1).reset_index(drop=True)

    train_data_X = train_data_all.drop('矿物类型', axis=1)
    test_data_X = test_data_all.drop('矿物类型', axis=1)

    if train_data_X.isnull().sum().sum() > 0:
        first_null_col_train = train_data_X.isnull().sum()[train_data_X.isnull().sum() > 0].index[0]
        train_data_X[first_null_col_train].fillna(train_data_X[first_null_col_train].mean(), inplace=True)
    if test_data_X.isnull().sum().sum() > 0:
        first_null_col_test = test_data_X.isnull().sum()[test_data_X.isnull().sum() > 0].index[0]
        test_data_X[first_null_col_test].fillna(test_data_X[first_null_col_test].mean(), inplace=True)

    null_num_sorted = test_data_X.isnull().sum().sort_values(ascending=True)
    filling_feature = []

    for i in null_num_sorted.index:
        filling_feature.append(i)
        if null_num_sorted[i] != 0:
            X_train_temp = train_data_X[filling_feature].drop(i, axis=1)
            y_train_temp = train_data_X[i]
            X_test_temp = test_data_X[filling_feature].drop(i, axis=1)

            # 核心修复：使用联合掩码，确保 X_train 和 y_train 的索引完全对齐且无缺失
            valid_idx = X_train_temp.notna().all(axis=1) & y_train_temp.notna()
            X_train = X_train_temp.loc[valid_idx]
            y_train = y_train_temp.loc[valid_idx]

            row_numbers_mg_null = test_data_X[test_data_X[i].isnull()].index.tolist()
            X_test = X_test_temp.loc[row_numbers_mg_null]

            regr = RandomForestRegressor(n_estimators=100, random_state=42)
            regr.fit(X_train, y_train)
            y_pred = regr.predict(X_test)

            test_data_X.loc[row_numbers_mg_null, i] = y_pred
            print(f'完成测试数据集中的 {i} 列数据的填充 (随机森林)')
    return test_data_X, test_data_all.矿物类型
# ============================================
# 主程序：读取数据、划分、应用六种方法并保存
# ============================================
if __name__ == "__main__":

    # 1. 读取原始数据
    data = pd.read_excel("D:\\yyklwj\\PycharmProjects\\bigdata_ai40\\jiqixuexi\\矿物数据.xls")
    data = data[data['矿物类型'] != 'E']  # 删除E类

    # 2. 分离特征和标签
    X = data.drop(['矿物类型', '序号'], axis=1)
    y = data['矿物类型']

    # 3. 标签编码
    label_dict = {"A": 0, "B": 1, "C": 2, "D": 3}
    y = y.map(label_dict)

    # 4. 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # 5. 将所有特征列转为数值，非法值变为NaN
    for col in X_train.columns:
        X_train[col] = pd.to_numeric(X_train[col], errors='coerce')
        X_test[col] = pd.to_numeric(X_test[col], errors='coerce')


    # 6. 定义保存函数
    def save_result(X_train_filled, y_train_filled, X_test_filled, y_test_filled, method_name):
        train_df = X_train_filled.copy()
        train_df['矿物类型'] = y_train_filled.values
        test_df = X_test_filled.copy()
        test_df['矿物类型'] = y_test_filled.values

        train_df.to_csv(os.path.join(SAVE_DIR, f"训练数据_{method_name}.csv"), index=True, encoding='utf-8-sig')
        test_df.to_csv(os.path.join(SAVE_DIR, f"测试数据_{method_name}.csv"), index=True, encoding='utf-8-sig')
        print(f"✅ {method_name} 已保存")


    # ============ 调用所有填充方法 ============

    # 1. CCA（缺失值删除）
    X_train_cca, y_train_cca = cca_train_fill(X_train, y_train)
    X_test_cca, y_test_cca = cca_test_fill(X_train, y_train, X_test, y_test)
    save_result(X_train_cca, y_train_cca, X_test_cca, y_test_cca, "缺失值删除填充")

    # 2. 均值填充
    X_train_mean, y_train_mean = mean_train_fill(X_train, y_train)
    X_test_mean, y_test_mean = mean_test_fill(X_train, y_train, X_test, y_test)
    save_result(X_train_mean, y_train_mean, X_test_mean, y_test_mean, "平均值填充")

    # 3. 中位数填充
    X_train_median, y_train_median = median_train_fill(X_train, y_train)
    X_test_median, y_test_median = median_test_fill(X_train, y_train, X_test, y_test)
    save_result(X_train_median, y_train_median, X_test_median, y_test_median, "中位数填充")

    # 4. 众数填充
    X_train_mode, y_train_mode = mode_train_fill(X_train, y_train)
    X_test_mode, y_test_mode = mode_test_fill(X_train, y_train, X_test, y_test)
    save_result(X_train_mode, y_train_mode, X_test_mode, y_test_mode, "众数填充")

    # 5. 线性回归填充
    X_train_lr, y_train_lr = lr_train_fill(X_train, y_train)
    X_test_lr, y_test_lr = lr_test_fill(X_train, y_train, X_test, y_test)
    save_result(X_train_lr, y_train_lr, X_test_lr, y_test_lr, "线性回归填充")

    # 6. 随机森林填充
    X_train_rf, y_train_rf = rf_train_fill(X_train, y_train)
    X_test_rf, y_test_rf = rf_test_fill(X_train, y_train, X_test, y_test)
    save_result(X_train_rf, y_train_rf, X_test_rf, y_test_rf, "随机森林填充")




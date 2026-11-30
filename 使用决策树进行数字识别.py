import numpy as np
import cv2
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 1. 读取图像并转为灰度
img = cv2.imread("D:\\yyklwj\\PycharmProjects\\bigdata_ai40\\jiqixuexi\\digits.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 2. 分割图像为 50×100 个小数字（每个 20×20）
cells = [np.hsplit(row, 100) for row in np.vsplit(gray, 50)]
x = np.array(cells)   # 形状 (50, 100, 20, 20)

# 3. 划分训练集（前50列）和测试集（后50列）
train = x[:, :50]     # (50, 50, 20, 20) -> 2500 张
test  = x[:, 50:100]  # (50, 50, 20, 20) -> 2500 张

# 4. 展平为特征向量（每张图 400 像素）
train_new = train.reshape(-1, 400).astype(np.float32)
test_new  = test.reshape(-1, 400).astype(np.float32)

# 5. 生成标签（每个数字出现 250 次）
k = np.arange(10)
labels = np.repeat(k, 250)          # 长度 2500
train_labels = labels               # 一维数组即可
test_labels  = np.repeat(k, 250)

# 6. 创建决策树分类器（防止过拟合，限制深度）
dt = DecisionTreeClassifier(
    max_depth=20,          # 限制最大深度，防止过拟合（可调）
    min_samples_split=5,   # 内部节点再划分所需最小样本数
    min_samples_leaf=2,    # 叶子节点最少样本数
    random_state=42        # 固定随机种子保证可复现
)

# 7. 训练
dt.fit(train_new, train_labels)

# 8. 预测测试集
pred_labels = dt.predict(test_new)

# 9. 计算准确率
accuracy = accuracy_score(test_labels, pred_labels) * 100
print(f"当前使用决策树识别手写数字的准确率为：{accuracy:.2f}%")
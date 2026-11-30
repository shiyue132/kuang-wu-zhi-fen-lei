import numpy as np
import cv2
from sklearn.ensemble import RandomForestClassifier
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
test_labels  = np.repeat(k, 250)    # 测试标签同样

# 6. 创建随机森林分类器（参数可调）
rf = RandomForestClassifier(
    n_estimators=100,      # 树的数量
    max_depth=20,          # 最大深度
    random_state=42,       # 固定随机种子，保证可复现
    n_jobs=-1              # 使用所有CPU核心加速
)

# 7. 训练
rf.fit(train_new, train_labels)

# 8. 预测测试集
pred_labels = rf.predict(test_new)

# 9. 计算准确率
accuracy = accuracy_score(test_labels, pred_labels) * 100
print(f"当前使用随机森林识别手写数字的准确率为：{accuracy:.2f}%")
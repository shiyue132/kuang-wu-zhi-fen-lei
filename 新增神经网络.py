import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import os

# ========== 加载数据（因为原始变量未定义，所以补充此段） ==========
# 选择一种填充方法（可以换成其他方法）
METHOD = '平均值填充'   # 可选：缺失值删除填充、中位数填充、众数填充、线性回归填充、随机森林填充
BASE_DIR = r'D:\yyklwj\PycharmProjects\bigdata_ai40\jiqixuexi\矿物质分类\file_data'

train_path = os.path.join(BASE_DIR, f"训练数据_{METHOD}.csv")
test_path  = os.path.join(BASE_DIR, f"测试数据_{METHOD}.csv")

train_df = pd.read_csv(train_path, encoding='utf-8-sig')
test_df  = pd.read_csv(test_path, encoding='utf-8-sig')

# 删除自动生成的索引列（如果有）
for df in [train_df, test_df]:
    if 'Unnamed: 0' in df.columns:
        df.drop('Unnamed: 0', axis=1, inplace=True)

# 构造您原始代码中需要的变量
train_data_x = train_df.drop('矿物类型', axis=1)
train_data_y = train_df['矿物类型']
test_data_x  = test_df.drop('矿物类型', axis=1)
test_data_y  = test_df['矿物类型']

# ========== 以下是您的原始代码（修正了错误） ==========
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(13, 32)
        self.fc2 = nn.Linear(32, 64)
        self.fc3 = nn.Linear(64, 4)

    def forward(self, x):
        x = torch.relu(self.fc1(x))       # 去掉 .forward
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)                      # 必须经过 fc3
        return x

# 转为 Tensor
X_train = torch.tensor(train_data_x.values, dtype=torch.float32)
Y_train = torch.tensor(train_data_y.values, dtype=torch.long)   # 指定 long
X_test  = torch.tensor(test_data_x.values, dtype=torch.float32)
Y_test  = torch.tensor(test_data_y.values, dtype=torch.long)    # 补上点号

model = Net()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

def evaluate_model(model, X_data, Y_data, train_or_test):
    size = len(X_data)
    with torch.no_grad():
        predictions = model(X_data)
        correct = (predictions.argmax(1) == Y_data).type(torch.float).sum().item()
        correct /= size
        print(f"{train_or_test}: \t Accuracy: {100 * correct:.2f}%")
    return correct

epochs = 15000
accs = []
for epoch in range(epochs):
    outputs = model(X_train)          # 直接调用
    loss = criterion(outputs, Y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 100 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')   # item() 修正
        train_acc = evaluate_model(model, X_train, Y_train, 'train')
        test_acc = evaluate_model(model, X_test, Y_test, 'test')
        accs.append(test_acc * 100)

# 保存结果（定义 result_data）
if accs:
    net_result = {'acc': max(accs)}
else:
    net_result = {'acc': 0.0}

result_data = {}
result_data['net'] = net_result
print(f"最佳测试准确率: {net_result['acc']:.2f}%")
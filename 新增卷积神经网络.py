import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import os

# ========== 加载数据（与之前相同） ==========
METHOD = '平均值填充'   # 可换其他
BASE_DIR = r'D:\yyklwj\PycharmProjects\bigdata_ai40\jiqixuexi\矿物质分类\file_data'

train_path = os.path.join(BASE_DIR, f"训练数据_{METHOD}.csv")
test_path  = os.path.join(BASE_DIR, f"测试数据_{METHOD}.csv")

train_df = pd.read_csv(train_path, encoding='utf-8-sig')
test_df  = pd.read_csv(test_path, encoding='utf-8-sig')

for df in [train_df, test_df]:
    if 'Unnamed: 0' in df.columns:
        df.drop('Unnamed: 0', axis=1, inplace=True)

train_data_x = train_df.drop('矿物类型', axis=1)
train_data_y = train_df['矿物类型']
test_data_x  = test_df.drop('矿物类型', axis=1)
test_data_y  = test_df['矿物类型']

X_train = torch.tensor(train_data_x.values, dtype=torch.float32)
Y_train = torch.tensor(train_data_y.values, dtype=torch.long)
X_test  = torch.tensor(test_data_x.values, dtype=torch.float32)
Y_test  = torch.tensor(test_data_y.values, dtype=torch.long)

# ========== 修正后的 1D 卷积网络 ==========
class ConvNet1D(nn.Module):
    def __init__(self, num_features, num_classes):
        super(ConvNet1D, self).__init__()
        # 输入形状: (batch, 1, num_features)  -> 经过 unsqueeze(1)
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()          # 使用 ReLU 避免梯度消失
        # 全局平均池化后，特征长度为 64（因为卷积不改变长度，padding=1保持长度不变）
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        # x 形状: (batch, num_features)
        x = x.unsqueeze(1)             # (batch, 1, num_features)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        # 全局平均池化：沿特征维度取平均 -> (batch, 64)
        x = x.mean(dim=2)
        x = self.fc(x)
        return x

# 实例化模型
model = ConvNet1D(num_features=13, num_classes=4)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)  # 也可改为 SGD

# ========== 训练循环（与您原逻辑一致） ==========
num_epochs = 15000
accs = []
for epoch in range(num_epochs):
    outputs = model(X_train)
    loss = criterion(outputs, Y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
        # 训练集准确率
        with torch.no_grad():
            pred_train = model(X_train)
            train_acc = (pred_train.argmax(1) == Y_train).float().mean().item()
            print(f'Train Accuracy: {100 * train_acc:.2f}%')
            # 测试集准确率
            pred_test = model(X_test)
            test_acc = (pred_test.argmax(1) == Y_test).float().mean().item()
            print(f'Test Accuracy: {100 * test_acc:.2f}%')
            accs.append(test_acc * 100)

# 保存最佳测试准确率
if accs:
    cnn_result = {'acc': max(accs)}
else:
    cnn_result = {'acc': 0.0}
result_data = {}
result_data['cnn'] = cnn_result
print(f"最佳测试准确率: {cnn_result['acc']:.2f}%")
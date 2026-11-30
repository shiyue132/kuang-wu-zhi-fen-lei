import torch
import torch.nn as nn
import torch.optim as optim

class Net(nn.Module):
    def __init__(self):
        super(Net,self).__init__()
        self.fc1 = nn.Linear(13,32)
        self.fc2 = nn.Linear(32,64)
        self.fc3 = nn.Linear(64,4)

    def forward(self,x):
        x = torch.sigmoid(self.fc1.forward(x))
        x = torch.sigmoid(self.fc2(x))
        return x

X_train = torch.tensor(train_data_x.values,dtype=torch.float32)
Y_train = torch.tensor(train_data_y.values)
X_test = torch.tensor(test_data_x.values,dtype=torch.float32)
Y_test = torch.tensor(test_data_y.values)

model = Net()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(),lr=0.001)


def evaluate_model(model,X_data,Y_data,train_or_test):
    size = len(X_data)

    with torch.no_grad():
        predictions = model(X_data)
        correct = (predictions.argmax(1) == Y_data).type(torch.float).sum().item()
        correct /= size
        print(f"{train_or_test}: \t Accuracy:{(100 * correct)}%")

epochs = 15000
accs = []
for epoch in range(epochs):

    outputs = model.forward(X_train)

    loss = criterion(outputs,Y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 100 == 0:
        print(f'Epoch[{epoch + 1}/{epochs}], Loss:{loss.item():.4f}')
        train_acc = evaluate_model(model,X_train,Y_train,'train')
        test_acc = evaluate_model(model, X_test, Y_test, 'test')
        accs.append(test_acc*100)
net_result = {}
net_result['acc'] = max(accs)
result_data['net'] = net_result

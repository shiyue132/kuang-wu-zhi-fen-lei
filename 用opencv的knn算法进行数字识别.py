import numpy as np
import cv2

img = cv2.imread("D:\\yyklwj\\PycharmProjects\\bigdata_ai40\\jiqixuexi\\digits.png")
gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)   #转换为灰度图

#将原始图像划分成独立的数字，每个数字大小为20*20，共计5000个
a = np.vsplit(gray, 50)
cells = [np.hsplit(row,100) for row in np.vsplit(gray, 50)]
#装进array，形状（50，100，20，20）,50行，100列，每个图像20*20大小
x = np.array(cells)

train = x[ : , :50]   #划分为训练集和测试集：比例各占一半
test = x[:,50:100]

# 将数据构造为符合KNN的输入，将每个数字的尺寸由20*20调整为1*400
train_new = train.reshape(-1,400).astype(np.float32)
test_new = test.reshape(-1,400).astype(np.float32)


k = np.arange(10)
labels = np.repeat(k,250)  #repeat重复数组中的元素，每个元素重复250次
train_labels = labels[:,np.newaxis]
test_labels = np.repeat(k,250)[:,np.newaxis]

knn = cv2.ml.KNearest_create()   #通过cv2创建一个knn模型
knn.train(train_new,cv2.ml.ROW_SAMPLE,train_labels)
ret,result,neighbours,dist = knn.findNearest(test_new,k=9)
#ret：表示查找操作是否成功
#result：浮点数数组，表示测试样本的预测标签
#neighbours：这是一个整数数组，表示与测试样本最近的k个邻居的索引。
#dist：这是一个浮点数数组，表示测试样本与每个最近邻居之间的距离。


matches = result == test_labels
correct = np.count_nonzero(matches)
accuracy = correct*100.0/result.size
print("当前使用KNN识别手写数字的准确率为{}%：".format(accuracy))


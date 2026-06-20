import torch 
from torch.utils import data # 获取迭代数据
from torch.autograd import Variable # 获取变量
import torchvision
from torchvision.datasets import mnist # 获取数据集和数据预处理
import matplotlib.pyplot as plt
from time import *
import pretty_errors
import matplotlib.pyplot as plt
import numpy as np

random_seed = 1
torch.manual_seed(random_seed)

# 定义batch和epoch
batch_size=128
num_epochs=9

# 获取数据集
data_path = '.\mnistdata'
data_tf = torchvision.transforms.Compose(
    [
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize([0.1307],[0.3081])
    ]
)
# Normalize()转换使用的值0.1307和0.3081是MNIST数据集的全局平均值和标准偏差
train_data = mnist.MNIST(data_path,train=True,transform=data_tf,download=True)
test_data = mnist.MNIST(data_path,train=False,transform=data_tf,download=True)
print(train_data)
train_loader = data.DataLoader(train_data,batch_size=batch_size,shuffle=True,pin_memory=False)
test_loader = data.DataLoader(test_data,batch_size=batch_size)

# 定义网络
class LeNet5(torch.nn.Module):
    def __init__(self):
        super(LeNet5,self).__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=2, bias=True),            
            torch.nn.MaxPool2d(kernel_size=2),

            torch.nn.Conv2d(in_channels=6,out_channels=16,kernel_size=5,stride=1,padding=0,bias=True),           
            torch.nn.MaxPool2d(kernel_size=2),
            
            torch.nn.Flatten()
            )
        self.classification = torch.nn.Sequential(
            torch.nn.Linear(16*5*5, 120),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(120, 84),
            torch.nn.Linear(84, 10),
            
        )
    
    def forward(self, input):
        x=self.features(input)
        output=self.classification(x)
        return output
# 定义优化器
lr=0.005 #学习率
momentum=0.8
device=torch.device("cuda" if torch.cuda.is_available() else "cpu" )
model=LeNet5().to(device)
print(model)
optimizer=torch.optim.SGD(model.parameters(),lr=lr,momentum=momentum)   

# 定义损失函数
closs=torch.nn.CrossEntropyLoss()


# 网络训练
def train(model,device,train_loader,optimizer,epoch,losses,accuracies):
    
    for idx,(t_data,t_target) in enumerate(train_loader):
        t_data,t_target=t_data.to(device),t_target.to(device)
        pred=model(t_data)#batch_size*10
        predictions = torch.argmax(pred, dim = 1)
        accuracy = torch.sum(predictions == t_target)/t_target.shape[0]
        loss=closs(pred,t_target)

        #SGD
        optimizer.zero_grad()#将上一步的梯度清0
        loss.backward()#重新计算梯度
        optimizer.step()#更新参数
        if idx%50==0:
            
            print("epoch:{},iteration:{},loss:{},accuracy:{}".format(epoch,idx,loss.item(),accuracy))
            losses.append(loss.item()) #每50批数据采样一次loss，记录下来，用来画图可视化分析。
            accuracies.append(accuracy.item())    

# 网络测试
def test(model,valid_loader,criterion,valid_loss,valid_acc):
    model.eval()
    correct=0#预测对了几个。
    loss=0
    with torch.no_grad():
        for idx,(t_data,t_target) in enumerate(test_loader):
            t_data,t_target=t_data.to(device),t_target.to(device)
            pred=model(t_data)#batch_size*10
            pred_class=pred.argmax(dim=1)#batch_size*10->batch_size*1

            correct+=pred_class.eq(t_target.view_as(pred_class)).sum().item()
            loss+=closs(pred,t_target).item()

        acc_mean=correct/len(test_data)
        loss_mean=loss/len(test_loader)
        valid_loss.append(loss_mean)
        valid_acc.append(acc_mean)
        print("loss:{},accuracy:{},".format(loss_mean,acc_mean))
    model.train()
    

train_curve=[]#记录起来用来画图的，可以画出损失随着迭代次数而下降。
train_acc=[]
valid_curve=[]
valid_acc=[]

model.train(True)
for epoch in range(num_epochs):
    train(model,device,train_loader,optimizer,epoch,train_curve,train_acc)
    test(model,test_loader,closs,valid_curve,valid_acc)

train_x = range(len(train_curve))
train_y = train_curve

train_iters = len(train_loader)
valid_x = np.arange(1, len(valid_curve)+1) * 10*1-1 # 由于valid中记录的是epochloss，需要对记录点进行转换到iterations
valid_y = valid_curve
torch.save(model.state_dict(), 'whole_CatDog_params.pth')# 保存网络模型及参数

# 画图
plt.figure(figsize=(8,3))
plt.gcf().subplots_adjust(bottom=0.15)

plt.subplot(1,2,1)
plt.plot(train_x, train_y, label='Train')
plt.plot(valid_x, valid_y, label='Test', marker='o', markersize='2.5',alpha=0.85)
plt.ylabel('loss value')
plt.xlabel('Iteration')
plt.legend(loc='upper right')
plt.title('CrossEntropyLoss')

plt.subplot(1,2,2)
plt.plot(train_x, train_acc, label='Train')
plt.plot(valid_x, valid_acc, label='Test', marker='o', markersize='2.5',alpha=0.85)
plt.ylabel('accuracy')
plt.xlabel('Iteration')
plt.legend(loc='lower right')
plt.title('Accuracy')
    
    
plt.tight_layout
plt.savefig('figure1.png',dpi=300)

plt.show()




import pretty_errors
from torchvision.models import alexnet
import torch
from torchvision import transforms, datasets
import torch.nn as nn
from torch.utils.data import DataLoader
from time import *
import matplotlib.pyplot as plt
import numpy as np

random_seed = 1
torch.manual_seed(random_seed)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 加载模型
def get_model(path_state_dict, vis_model=False):
    """
    创建模型，加载参数
    :param path_state_dict:
    :return:
    """
    model = alexnet()
    pretrained_state_dict = torch.load(path_state_dict)
    model.load_state_dict(pretrained_state_dict)

    if vis_model:
        print(model)

    return model


if __name__ == "__main__":

    # config
    # data_dir = os.path.join(BASE_DIR, "..", "data", "train")
    # 读取预训练模型
    path_state_dict = './alexnet-owt-7be5be79.pth'
    # 二分类，设置类为2
    num_classes = 2

    device="cuda" if torch.cuda.is_available() else "cpu"
    MAX_EPOCH = 3       # 可自行修改,设置大效果会好点
    BATCH_SIZE = 64     # 可自行修改,内存大可以设置大点,速度快点
    LR = 0.001          # 可自行修改
    log_interval = 1    # 可自行修改
    val_interval = 1    # 可自行修改
    classes = 2
    start_epoch = -1
    lr_decay_step = 1   # 可自行修改

    # ============================ step 1/5 数据 ============================
    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((256)),      # (256, 256) 区别
        transforms.CenterCrop(256),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])

    normalizes = transforms.Normalize(norm_mean, norm_std)
    valid_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.TenCrop(224, vertical_flip=False),
        transforms.Lambda(lambda crops: torch.stack([normalizes(transforms.ToTensor()(crop)) for crop in crops])),
    ])

    # 构建MyDataset实例
    trianpath = r'.\kaggle\train_2000'
    testpath = r'.\kaggle\test_600'
    train_data = datasets.ImageFolder(trianpath, transform=train_transform)
    valid_data = datasets.ImageFolder(testpath, transform=valid_transform)

    # 构建DataLoder
    train_loader = DataLoader(dataset=train_data, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(dataset=valid_data, batch_size=64)

    
    # ============================ step 2/5 模型 ============================
    
    alexnet_model = get_model(path_state_dict, True)

    num_ftrs = alexnet_model.classifier._modules["6"].in_features
    alexnet_model.classifier._modules["6"] = nn.Linear(num_ftrs, num_classes)
    
    alexnet_model.to("cuda" if torch.cuda.is_available() else "cpu")
    # ============================ step 3/5 损失函数 ============================
    criterion = nn.CrossEntropyLoss()
    # ============================ step 4/5 优化器 ============================

    optimizer = torch.optim.SGD(alexnet_model.parameters(), lr=LR, momentum=0.9)  # 选择优化器

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_decay_step, gamma=0.1)  # 设置学习率下降策略

    # ============================ step 5/5 训练 ============================
    train_curve = []
    train_acc=[]
    valid_curve = []
    valid_acc=[]
    for epoch in range(start_epoch + 1, MAX_EPOCH):

        loss_mean = 0.
        correct = 0.
        total = 0.

        alexnet_model.train()
        for i, data in enumerate(train_loader):

            # forward
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = alexnet_model(inputs)

            # backward
            optimizer.zero_grad()
            loss = criterion(outputs, labels)
            loss.backward()

            # update weights
            optimizer.step()

            # 统计分类情况
            predicted = torch.argmax(outputs.data, 1)
            total += labels.size(0)
            correct += torch.sum(predicted == labels)

            # 打印训练信息
            loss_mean += loss.item()
            train_curve.append(loss.item())
            train_acc.append(correct / total)
            if (i+1) % log_interval == 0:
                loss_mean = loss_mean / log_interval
                print("Training:Epoch[{:0>3}/{:0>3}] Iteration[{:0>3}/{:0>3}] Loss: {:.4f} Acc:{:.2%}".format(
                    epoch, MAX_EPOCH, i+1, len(train_loader), loss_mean, correct / total))
                loss_mean = 0.

        scheduler.step()  # 更新学习率

        # validate the model
        if (epoch+1) % val_interval == 0:

            correct_val = 0.
            total_val = 0.
            loss_val = 0.
            alexnet_model.eval()
            with torch.no_grad():
                for j, data in enumerate(valid_loader):
                    inputs, labels = data
                    inputs, labels = inputs.to(device), labels.to(device)

                    bs, ncrops, c, h, w = inputs.size()     # [4, 10, 3, 224, 224
                    outputs = alexnet_model(inputs.view(-1, c, h, w))
                    outputs_avg = outputs.view(bs, ncrops, -1).mean(1)

                    loss = criterion(outputs_avg, labels)

                    predicted = torch.argmax(outputs_avg.data, 1)
                    total_val += labels.size(0)
                    correct_val += torch.sum(predicted == labels)

                    loss_val += loss.item()

                loss_val_mean = loss_val/len(valid_loader)
                valid_curve.append(loss_val_mean)
                valid_acc.append(correct_val / total_val)
                print("Valid:\t Epoch[{:0>3}/{:0>3}] Iteration[{:0>3}/{:0>3}] Loss: {:.4f} Acc:{:.2%}".format(
                    epoch, MAX_EPOCH, j+1, len(valid_loader), loss_val_mean, correct_val / total_val))
            alexnet_model.train()

    train_x = range(len(train_curve))
    train_y = train_curve

    train_iters = len(train_loader)
    valid_x = np.arange(1, len(valid_curve)+1) * train_iters*val_interval # 由于valid中记录的是epochloss，需要对记录点进行转换到iterations
    valid_y = valid_curve
    # 保存网络模型及参数
    torch.save(alexnet_model.state_dict(), 'whole_CatDog_params.pth')
    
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

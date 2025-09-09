import torch
from torch.fx.experimental.migrate_gradual_types.constraint_transformation import transform_get_item
from torch.utils.data import Dataset,DataLoader
from torchvision import datasets
from torchvision.io import read_image
import pandas as pd
from network import PicNet
import torch.optim as optim
from torchvision import transforms
from function import four_digit_to_40_onehot
class NumberDataset(Dataset):
    def __init__(self, img_dir, labels_file, transform=None):
        self.img_dir = img_dir
        self.labels = pd.read_table(labels_file, header=None, dtype=str)
        self.transform = transform
    def __getitem__(self, item):
        img_path = self.img_dir + '%.4d'%item+'.jpg'
        image = read_image(img_path).float()
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(four_digit_to_40_onehot(self.labels.iloc[item,0]), dtype=torch.float32)  # tensor 化
        return image, label

    def __len__(self):
        return len(self.labels)

if __name__ == '__main__':
    # 图像没处理
    img_dir = "./data/image/"
    labels_file = "./data/label.txt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.Resize((60, 160)),           # 压缩图像
        transforms.ConvertImageDtype(torch.float),
        transforms.Normalize(mean=[0.5], std=[0.5])  # 归一化到[-1,1]
    ])

    number_dataset = NumberDataset(img_dir, labels_file, transform=transform)
    #print(number_dataset[0][0].shape)
    train_dataset, test_dataset = torch.utils.data.random_split(number_dataset,[0.7,0.3])
    batch_size = 8
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    model = PicNet()
    model.to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    epochs = 80
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)

    model.train()
    for epoch in range(epochs):
        model.train()
        num = 0
        correct = 0
        for i, sample in enumerate(train_loader):
            inputs, label = sample
            inputs = inputs.to(device)
            label = label.to(device)
            optimizer.zero_grad()
            output = model(inputs)
            loss = loss_fn(output, label)
            #print(output.shape[0])
            for batch in range(output.shape[0]):
                for j in range(4):
                    num += 1
                    if torch.argmax(output[batch, j*10:j*10+10], dim=0) == torch.argmax(label[batch, j*10:j*10+10], dim=0):
                        correct += 1
            loss.backward()
            optimizer.step()
        print("训练次数： {}，Loss： {}".format(epoch, loss.item()))
        print("正确率：{}".format(float(correct)/num))

        model.eval()
        torch.save(model.state_dict(), "model/model_weight.pth")

        with torch.no_grad():
            num = 0
            correct = 0
            for sample in test_loader:
                inputs, label = sample
                inputs = inputs.to(device)
                label = label.to(device)
                outputs = model(inputs)
                for batch in range(outputs.shape[0]):
                    for j in range(4):
                        num += 1
                        if torch.argmax(outputs[batch, j*10:j*10+10], dim=0) == torch.argmax(label[batch, j*10:j*10+10], dim=0):
                            correct += 1
            print("测试集正确率：{}".format(float(correct)/num))



        



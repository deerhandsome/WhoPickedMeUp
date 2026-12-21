import paddle
import torch
import torch.nn as nn

from nets.network_resnet50.resnet18 import resnet18
import torch.nn.functional as F
from torchvision import datasets, models, transforms


class Siamese(nn.Module):
    def __init__(self, pretrained=False):
        super(Siamese, self).__init__()
        self.resnet = resnet18(pretrained)
        del self.resnet.avgpool
        del self.resnet.fc
        flat_shape = 25088
        self.fully_connect1 = torch.nn.Linear(flat_shape, 512)
        self.fully_connect2 = torch.nn.Linear(512, 1)
        # self.fully_connect2 = torch.nn.Linear(512, 1)

    def forward(self, x):
        x1, x2 = x
        # ------------------------------------------#
        #   我们将两个输入传入到主干特征提取网络
        # ------------------------------------------#
        x1 = self.resnet.conv1(x1)
        x1 = self.resnet.bn1(x1)
        x1 = self.resnet.relu(x1)
        x1 = self.resnet.maxpool(x1)

        x1 = self.resnet.layer1(x1)
        x1 = self.resnet.layer2(x1)
        x1 = self.resnet.layer3(x1)
        x1 = self.resnet.layer4(x1)

        x2 = self.resnet.conv1(x2)
        x2 = self.resnet.bn1(x2)
        x2 = self.resnet.relu(x2)
        x2 = self.resnet.maxpool(x2)

        x2 = self.resnet.layer1(x2)
        x2 = self.resnet.layer2(x2)
        x2 = self.resnet.layer3(x2)
        x2 = self.resnet.layer4(x2)

        # -------------------------#
        #   相减取绝对值
        # -------------------------#
        x11 = torch.flatten(x1, 1)
        x22 = torch.flatten(x2, 1)

        x = torch.abs(x11 - x22)

        # -------------------------#
        #   进行两次全连接
        # -------------------------#
        pca = self.fully_connect1(x)
        x_ = self.fully_connect2(pca)

        return pca, x_

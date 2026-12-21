import paddle
import torch
import torch.nn as nn

from nets.network_shufflenet.shufflenetV2 import shufflenet_v2_x1,shufflenet_v2_x0_5
import torch.nn.functional as F
from torchvision import datasets, models, transforms


class Siamese(nn.Module):
    def __init__(self, pretrained=False):
        super(Siamese, self).__init__()
        self.model = shufflenet_v2_x0_5(pretrained)
        del self.model.fc
        flat_shape = 50176
        self.fully_connect1 = torch.nn.Linear(flat_shape, 1)
        # self.fully_connect2 = torch.nn.Linear(512, 1)

    def forward(self, x):
        x1, x2 = x
        # ------------------------------------------#
        #   我们将两个输入传入到主干特征提取网络
        # ------------------------------------------#
        x1 = self.model.conv1(x1)
        x1 = self.model.maxpool(x1)
        x1 = self.model.stage2(x1)
        x1 = self.model.stage3(x1)
        x1 = self.model.stage4(x1)
        x1 = self.model.conv5(x1)

        x2 = self.model.conv1(x2)
        x2 = self.model.maxpool(x2)
        x2 = self.model.stage2(x2)
        x2 = self.model.stage3(x2)
        x2 = self.model.stage4(x2)
        x2 = self.model.conv5(x2)


        # -------------------------#
        #   相减取绝对值
        # -------------------------#
        x11 = torch.flatten(x1, 1)
        x22 = torch.flatten(x2, 1)

        x = torch.abs(x11 - x22)

        # -------------------------#
        #   进行两次全连接
        # -------------------------#
        x = self.fully_connect1(x)

        return x

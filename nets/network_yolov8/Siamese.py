import torch
import torch.nn as nn

from ultralytics import YOLO

class Siamese(nn.Module):
    def __init__(self):
        super(Siamese, self).__init__()
        self.model = YOLO('yolov8m-cls.pt')
        flat_shape = 100352
        self.fully_connect1 = torch.nn.Linear(flat_shape, 1)
        # self.fully_connect2 = torch.nn.Linear(512, 1)

    def forward(self, x):
        x1, x2 = x
        # ------------------------------------------#
        #   我们将两个输入传入到主干特征提取网络
        # ------------------------------------------#
        x1 = self.model(x1)
        x2 = self.model(x2)

        # -------------------------#
        #   相减取绝对值
        # -------------------------#
        x11 = torch.flatten(x1, 1)
        x22 = torch.flatten(x2, 1)

        x_o = torch.abs(x11 - x22)

        # -------------------------#
        #   进行两次全连接
        # -------------------------#
        x = self.fully_connect1(x_o)
        # x = self.fully_connect2(x)

        return x_o, x

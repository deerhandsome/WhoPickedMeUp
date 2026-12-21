import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url

from nets.network_mobileVit.mobileVit import mobile_vit_small


class Siamese(nn.Module):
    def __init__(self, pretrained=False):
        super(Siamese, self).__init__()
        self.mobilevit = mobile_vit_small(pretrained)

        # ----------------------------------------------------#
        #   只保留特征提取层，并添加连接层进行训练
        # ----------------------------------------------------#
        del self.mobilevit.classifier
        # del self.mobilevit.conv_1x1_exp
        flat_shape = 31360
        self.fully_connect1 = torch.nn.Linear(flat_shape, 512)
        self.fully_connect2 = torch.nn.Linear(512, 1)

    def forward(self, x):
        x1, x2 = x
        # ------------------------------------------#
        #   我们将两个输入传入到主干特征提取网络
        # ------------------------------------------#
        x1 = self.mobilevit.conv_1(x1)
        x1 = self.mobilevit.layer_1(x1)
        x1 = self.mobilevit.layer_2(x1)

        x1 = self.mobilevit.layer_3(x1)
        x1 = self.mobilevit.layer_4(x1)
        x1 = self.mobilevit.layer_5(x1)
        x1 = self.mobilevit.conv_1x1_exp(x1)

        x2 = self.mobilevit.conv_1(x2)
        x2 = self.mobilevit.layer_1(x2)
        x2 = self.mobilevit.layer_2(x2)

        x2 = self.mobilevit.layer_3(x2)
        x2 = self.mobilevit.layer_4(x2)
        x2 = self.mobilevit.layer_5(x2)
        x2 = self.mobilevit.conv_1x1_exp(x2)

        # -------------------------#
        #   相减取绝对值
        # -------------------------#
        x1 = torch.flatten(x1, 1)
        x2 = torch.flatten(x2, 1)

        x_o = torch.abs(x1 - x2)
        # -------------------------#
        #   进行两次全连接
        # -------------------------#
        x = self.fully_connect1(x_o)
        x = self.fully_connect2(x)

        return x_o, x

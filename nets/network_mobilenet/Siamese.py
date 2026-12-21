import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url

from nets.network_mobilenet.mobilenet_v3 import mobilenet_v3_large
# from torchvision.models import mobilenet_v2, mobilenet_v3_large


class Siamese(nn.Module):
    def __init__(self, pretrained=False):
        super(Siamese, self).__init__()
        self.mobilenet = mobilenet_v3_large(pretrained)
        del self.mobilenet.classifier
        del self.mobilenet.avgpool
        flat_shape = 47040
        self.fully_connect = nn.Sequential(
            nn.Linear(flat_shape, 512),
            nn.Linear(512, 1))
                      # nn.Hardswish(inplace=True),
                      # nn.Dropout(p=0.2, inplace=True),
                      # nn.Linear(512, 1))

    def forward(self, x):
        x1, x2 = x
        # ------------------------------------------#
        #   我们将两个输入传入到主干特征提取网络
        # ------------------------------------------#
        x1 = self.mobilenet.features(x1)

        x2 = self.mobilenet.features(x2)

        # -------------------------#
        #   相减取绝对值
        # -------------------------#
        x11 = torch.flatten(x1, 1)
        x22 = torch.flatten(x2, 1)
        x_o = torch.abs(x11 - x22)
        # -------------------------#
        #   进行两次全连接
        # -------------------------#
        x = self.fully_connect(x_o)

        return x

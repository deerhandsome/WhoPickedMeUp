import os
import warnings

warnings.filterwarnings("ignore")

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchsummary import summary

from nets.network_mobilenet.Siamese import Siamese
from dataloder.dataloader import SiameseDataset, dataset_collate
from nets.network_mobilenet.helper import get_image_num
from utils.utils_fit import fit_one_epoch
import torch.nn.functional as F


class ContrastiveLoss(torch.nn.Module):
    """
    Contrastive loss function.
    Based on: http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf
    """

    def __init__(self, margin=2.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        euclidean_distance = F.pairwise_distance(output1, output2, keepdim=True)
        loss_contrastive = torch.mean((1 - label) * torch.pow(euclidean_distance, 2) +
                                      (label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2))

        return loss_contrastive


if __name__ == "__main__":
    Cuda = True
    # ----------------------------------------------------#
    #   数据集存放的路径
    # ----------------------------------------------------#
    dataset_path = "./datasets/datasets_224/"
    # ----------------------------------------------------#
    #   输入图像的大小，默认为105,105,3
    # ----------------------------------------------------#
    input_shape = [224, 224, 3]
    # -------------------------------#
    #   用于指定是否使用预训练权重
    # -------------------------------#
    pretrained = True
    # ----------------------------------------------------#
    #   训练集和验证集的比例。
    # ----------------------------------------------------#
    train_ratio = 0.8
    images_num = get_image_num(dataset_path)
    num_train = int(images_num * train_ratio)
    num_val = images_num - num_train

    Batch_size = 16
    Lr = 5e-4
    Init_epoch = 0
    Freeze_epoch = 200

    epoch_step = num_train // Batch_size
    epoch_step_val = num_val // Batch_size

    if epoch_step == 0 or epoch_step_val == 0:
        raise ValueError('数据集过小，无法进行训练，请扩充数据集。')

    train_dataset = SiameseDataset(input_shape, dataset_path, num_train, num_val, train=True)
    val_dataset = SiameseDataset(input_shape, dataset_path, num_train, num_val, train=False)
    gen = DataLoader(train_dataset, batch_size=Batch_size, num_workers=4, pin_memory=True,
                     drop_last=True, collate_fn=dataset_collate)
    gen_val = DataLoader(val_dataset, batch_size=Batch_size, num_workers=4, pin_memory=True,
                         drop_last=True, collate_fn=dataset_collate)

    model = Siamese(pretrained).cuda()
    summary(model, input_size=(2, 3, 224, 224))

    model_train = model.train()

    loss = nn.BCELoss()
    optimizer = optim.Adam(model_train.parameters(), Lr)
    fit_one_epoch(model_train, model, loss, optimizer, Init_epoch, epoch_step, epoch_step_val, gen, gen_val,
                  Freeze_epoch, Cuda, "mobilenetv3")

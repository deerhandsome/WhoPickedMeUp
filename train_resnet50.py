import os
import warnings

warnings.filterwarnings("ignore")

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchsummary import summary
from keras import backend as K

from nets.network_resnet50.Siamese import Siamese
from dataloder.dataloader import SiameseDataset, dataset_collate
from nets.network_resnet50.helper import get_image_num
from utils.utils_fit import fit_one_epoch

if __name__ == "__main__":
    Cuda = True
    # ----------------------------------------------------#
    #   数据集存放的路径
    # ----------------------------------------------------#
    dataset_path = "./datasets/datasets2_224/"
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
    Lr = 1e-5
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


    # def contrastive_loss_function(euclidean_distance, label, margin=2.0):
    #     label = label.float()
    #     euclidean_distance = euclidean_distance.float()
    #     loss_contrastive = torch.mean((1 - label) * torch.pow(euclidean_distance, 2) +
    #                                   (label) * torch.pow(torch.clamp(margin - euclidean_distance, min=0.0),
    #                                                       2))
    #     return loss_contrastive

    def contrastive_loss(y_true, y_pred):
        '''Contrastive loss from Hadsell-et-al.'06
        http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf
        '''
        margin = 1
        y_true = y_true.data.cpu().numpy()
        y_pred = y_pred.data.cpu().numpy()
        square_pred = K.square(y_pred)
        margin_square = K.square(K.maximum(margin - y_pred, 0))
        return K.mean(y_true * square_pred + (1 - y_true) * margin_square)


    loss = nn.BCELoss()
    # for param in model_train.parameters():
    #     param.requires_grad = False
    optimizer = optim.Adam(model_train.parameters(), Lr)
    fit_one_epoch(model_train, model, loss, optimizer, Init_epoch, epoch_step, epoch_step_val, gen, gen_val,
                  Freeze_epoch, Cuda, "resnet50_32x4d")

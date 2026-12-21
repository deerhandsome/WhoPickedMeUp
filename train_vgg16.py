import os

from matplotlib import ticker
from sklearn.metrics import precision_score, recall_score
from torchsummary import summary

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from tqdm import tqdm
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from nets.network_vgg16.Siamese import Siamese
from dataloder.dataloader import SiameseDataset, dataset_collate


# ----------------------------------------------------#
#   计算图片总数
# ----------------------------------------------------#
def get_image_num(path):
    num = 0
    train_path = os.path.join(path)
    for character in os.listdir(train_path):
        # ----------------------------------------------------#
        #   在大众类下遍历小种类。
        # ----------------------------------------------------#
        character_path = os.path.join(train_path, character)
        num += len(os.listdir(character_path))
    return num


def get_lr(op):
    for param_group in op.param_groups:
        return param_group['lr']


def show_plot(iteration, loss):
    plt.plot(iteration, loss)
    plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(10))
    plt.show()


if __name__ == "__main__":
    # -------------------------------#
    #   是否使用Cuda
    # -------------------------------#
    Cuda = True
    # ----------------------------------------------------#
    #   数据集存放的路径
    # ----------------------------------------------------#
    dataset_path = "./datasets/datasets/"
    # ----------------------------------------------------#
    #   输入图像的大小，默认为105,105,3
    # ----------------------------------------------------#
    input_shape = [105, 105, 3]
    # -------------------------------#
    #   用于指定是否使用VGG预训练权重
    # -------------------------------#
    pretrained = True

    # ----------------------------------------------------#
    #   训练集和验证集的比例。
    # ----------------------------------------------------#
    train_ratio = 0.6
    images_num = get_image_num(dataset_path)
    num_train = int(images_num * train_ratio)
    num_val = images_num - num_train

    Batch_size = 10
    Lr = 1e-4
    Init_epoch = 0
    Freeze_epoch = 100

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

    model = Siamese(input_shape, pretrained).cuda()
    summary(model, input_size=(2, 3, 105, 105))
    model_train = model.train()

    if Cuda:
        model_train = torch.nn.DataParallel(model)
        cudnn.benchmark = True
        model_train = model_train.cuda()

    # class ContrastiveLoss(torch.nn.Module):
    #     def __init__(self, margin=1.0):
    #         super(ContrastiveLoss, self).__init__()
    #         self.margin = margin
    #
    #     def forward(self, euclidean_distance, label):
    #         # Calculate the euclidean distance and calculate the contrastive loss
    #         # euclidean_distance = F.pairwise_distance(output1, output2, keepdim=True)
    #
    #         loss_contrastive = torch.mean((1 - label) * torch.pow(euclidean_distance, 2) +
    #                                       (label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0),
    #                                                           2))
    #
    #         return loss_contrastive

    def contrastive_loss_function(euclidean_distance, label, margin=10.0):
        label = label.float()
        euclidean_distance = euclidean_distance.float()
        loss_contrastive = torch.mean((1 - label) * torch.pow(euclidean_distance, 2) +
                                      (label) * torch.pow(torch.clamp(margin - euclidean_distance, min=0.0),
                                                          2))
        return loss_contrastive

    loss = nn.BCELoss()

    # for param in model_train.parameters():
    #     param.requires_grad = False
    optimizer = optim.Adam(model_train.parameters(), Lr)
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.96)

    counter = []
    loss_history = []
    loss_history_val = []
    acc_history = []
    acc_history_val = []

    for epoch in range(Init_epoch, Freeze_epoch):
        total_loss = 0
        total_accuracy = 0

        val_loss = 0
        val_total_accuracy = 0

        val_precision = 0
        val_recall = 0

        print('Start Train')
        model_train.train()

        with tqdm(total=epoch_step, desc=f'Epoch {epoch + 1}/{Freeze_epoch}', postfix=dict, mininterval=0.3) as pbar:
            for iteration, batch in enumerate(gen):
                if iteration >= epoch_step:
                    break
                images, targets = batch[0], batch[1]
                with torch.no_grad():
                    if Cuda:
                        images = torch.from_numpy(images).type(torch.FloatTensor).cuda()
                        targets = torch.from_numpy(targets).type(torch.FloatTensor).cuda()
                    else:
                        images = torch.from_numpy(images).type(torch.FloatTensor)
                        targets = torch.from_numpy(targets).type(torch.FloatTensor)

                optimizer.zero_grad()
                outputs = model_train(images)
                result = nn.Sigmoid()(outputs)
                output = loss(result, targets)
                output.backward()
                optimizer.step()

                with torch.no_grad():
                    equal = torch.eq(torch.round(result), targets)
                    accuracy = torch.mean(equal.float())

                total_loss += output.item()
                total_accuracy += accuracy.item()

                pbar.set_postfix(**{'total_loss': total_loss / (iteration + 1),
                                    'acc': total_accuracy / (iteration + 1),
                                    'lr': get_lr(optimizer)})
                pbar.update(1)
            loss_history.append(total_loss / (iteration + 1))
            acc_history.append(total_accuracy / (iteration + 1))
            print('Finish Train')

        model_train.eval()
        print('Start Validation')

        with tqdm(total=epoch_step_val, desc=f'Epoch {epoch + 1}/{Freeze_epoch}', postfix=dict,
                  mininterval=0.3) as pbar:
            for iteration, batch in enumerate(gen_val):
                if iteration >= epoch_step_val:
                    break
                images_val, targets_val = batch[0], batch[1]

                with torch.no_grad():
                    if Cuda:
                        images_val = torch.from_numpy(images_val).type(torch.FloatTensor).cuda()
                        targets_val = torch.from_numpy(targets_val).type(torch.FloatTensor).cuda()
                    else:
                        images_val = torch.from_numpy(images_val).type(torch.FloatTensor)
                        targets_val = torch.from_numpy(targets_val).type(torch.FloatTensor)
                    outputs = nn.Sigmoid()(model_train(images_val))
                    output = loss(outputs, targets_val)

                    optimizer.zero_grad()
                    equal = torch.eq(torch.round(outputs), targets_val)
                    accuracy = torch.mean(equal.float())
                    t1 = torch.round(outputs).cpu().numpy()
                    t2 = targets_val.cpu().numpy()
                    precision = precision_score(t1, t2, average='macro')
                    recall = recall_score(t1, t2, average='micro')

                val_loss += output.item()
                val_total_accuracy += accuracy.item()
                val_precision += precision.item()
                val_recall += recall.item()

                pbar.set_postfix(**{'val_loss': val_loss / (iteration + 1),
                                    'acc': val_total_accuracy / (iteration + 1),
                                    'precession': val_precision / (iteration + 1),
                                    'val_recall': val_recall / (iteration + 1)})
                pbar.update(1)
            loss_history_val.append(val_loss / (iteration + 1))
            acc_history_val.append(val_total_accuracy / (iteration + 1))
            print('Finish Validation')
            print('Epoch:' + str(epoch + 1) + '/' + str(Freeze_epoch))
            print('Total Loss: %.3f || Val Loss: %.3f ' % (total_loss / epoch_step, val_loss / epoch_step_val))

        counter.append(epoch)
        lr_scheduler.step()

    show_plot(counter, loss_history)
    show_plot(counter, acc_history)
    show_plot(counter, loss_history_val)
    show_plot(counter, acc_history_val)

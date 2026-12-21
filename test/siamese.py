import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from PIL import Image
import datetime

from nets.network_resnet50.Siamese import Siamese as siamese


# ---------------------------------------------------#
#   使用自己训练好的模型预测需要修改model_path参数
# ---------------------------------------------------#
class Siamese(object):
    _defaults = {
        # -----------------------------------------------------#
        #   使用自己训练好的模型进行预测一定要修改model_path
        #   model_path指向logs文件夹下的权值文件
        # -----------------------------------------------------#
        "model_path": '../model_data/ep197-loss0.1994-val_loss0.5545-acc0.7448.pth',
        # -----------------------------------------------------#
        #   输入图片的大小。
        # -----------------------------------------------------#
        "input_shape": (105, 105, 3),
        # -------------------------------#
        #   是否使用Cuda
        #   没有GPU可以设置成False
        # -------------------------------#
        "cuda": True
    }

    @classmethod
    def get_defaults(cls, n):
        if n in cls._defaults:
            return cls._defaults[n]
        else:
            return "Unrecognized attribute name '" + n + "'"

    # ---------------------------------------------------#
    #   初始化Siamese
    # ---------------------------------------------------#
    def __init__(self, **kwargs):
        self.cuda = True
        self.model_path = '../model_data/ep197-loss0.1994-val_loss0.5545-acc0.7448.pth'
        self.input_shape = (105, 105, 3)
        self.__dict__.update(self._defaults)
        self.generate()

    # ---------------------------------------------------#
    #   载入模型
    # ---------------------------------------------------#
    def generate(self):
        # ---------------------------#
        #   载入模型与权值
        # ---------------------------#
        print('Loading weights into state dict...')
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = siamese()
        # model = torch.jit.load("model_cpu.pt")
        model.load_state_dict(torch.load(self.model_path, map_location=device), strict=False)
        self.net = model
        torch.no_grad()
        print('{} model loaded.'.format(self.model_path))

        if self.cuda:
            self.net = torch.nn.DataParallel(self.net)
            cudnn.benchmark = True
            self.net = self.net.cuda()

    def letterbox_image(self, image, size):
        image = image.convert("RGB")
        iw, ih = image.size
        w, h = size
        scale = min(w / iw, h / ih)
        nw = int(iw * scale)
        nh = int(ih * scale)

        image = image.resize((nw, nh), Image.BICUBIC)
        new_image = Image.new('RGB', size, (128, 128, 128))
        new_image.paste(image, ((w - nw) // 2, (h - nh) // 2))
        if self.input_shape[-1] == 1:
            new_image = new_image.convert("L")
        return new_image

    # ---------------------------------------------------#
    #   检测图片
    # ---------------------------------------------------#
    def detect_image(self, image_1, image_2, image_3, image_4):

        # ---------------------------------------------------#
        #   对输入图像进行不失真的resize
        # ---------------------------------------------------#
        image_1 = self.letterbox_image(image_1, [self.input_shape[1], self.input_shape[0]])
        image_2 = self.letterbox_image(image_2, [self.input_shape[1], self.input_shape[0]])
        image_3 = self.letterbox_image(image_3, [self.input_shape[1], self.input_shape[0]])
        image_4 = self.letterbox_image(image_4, [self.input_shape[1], self.input_shape[0]])

        # ---------------------------------------------------#
        #   对输入图像进行归一化
        # ---------------------------------------------------#
        photo_1 = np.asarray(image_1).astype(np.float64) / 255
        photo_2 = np.asarray(image_2).astype(np.float64) / 255
        photo_3 = np.asarray(image_3).astype(np.float64) / 255
        photo_4 = np.asarray(image_4).astype(np.float64) / 255

        if self.input_shape[-1] == 1:
            photo_1 = np.expand_dims(photo_1, -1)
            photo_2 = np.expand_dims(photo_2, -1)
            photo_3 = np.expand_dims(photo_3, -1)
            photo_4 = np.expand_dims(photo_4, -1)

        with torch.no_grad():
            # ---------------------------------------------------#
            #   添加上batch维度，才可以放入网络中预测
            # ---------------------------------------------------#
            photo_1 = torch.from_numpy(np.expand_dims(np.transpose(photo_1, (2, 0, 1)), 0)).type(torch.FloatTensor)
            photo_2 = torch.from_numpy(np.expand_dims(np.transpose(photo_2, (2, 0, 1)), 0)).type(torch.FloatTensor)
            photo_3 = torch.from_numpy(np.expand_dims(np.transpose(photo_3, (2, 0, 1)), 0)).type(torch.FloatTensor)
            photo_4 = torch.from_numpy(np.expand_dims(np.transpose(photo_4, (2, 0, 1)), 0)).type(torch.FloatTensor)

            if self.cuda:
                photo_1 = photo_1.cuda()
                photo_2 = photo_2.cuda()
                photo_3 = photo_3.cuda()
                photo_4 = photo_4.cuda()
            #
            # tensor_list = list()
            # tensor_list.append(photo_1)
            # tensor_list.append(photo_2)
            # final_tensor = torch.stack(tensor_list)

            # ---------------------------------------------------#
            #   获得预测结果，output输出为概率
            # ---------------------------------------------------#
            # start = datetime.datetime.now()
            output_future1 = self.net([photo_1, photo_2])[0]
            output_future2 = self.net([photo_3, photo_4])[0]
            # end = datetime.datetime.now()
            output1 = torch.nn.Sigmoid()(output_future1)
            output2 = torch.nn.Sigmoid()(output_future2)

            data_embed_collect = []
            label = ([0],[1])

            output_future1.squeeze()
            output_future2.squeeze()

            data_embed_collect.append(output_future1)
            data_embed_collect.append(output_future2)

            data_embed_npy = torch.stack(data_embed_collect, 0).cpu().detach().numpy()
            # label_c = torch.cat(label, axis=0).cpu().numpy()
            np.save("data_embed_npy.npy", data_embed_npy)
            np.save("label_npu.npy", label)


        # print('程序运行时间为: %s Seconds' % (end - start))
        return output1, output2


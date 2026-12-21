import numpy as np
from PIL import Image
import os
import glob
import datetime
import torch.utils.data.distributed
from matplotlib import pyplot as plt
from sklearn.manifold import TSNE

from siamese import Siamese


def get_fer_data(data, label):
    """
	该函数读取上一步保存的两个npy文件，返回data和label数据
    Args:
        data_path:
        label_path:

    Returns:
        data: 样本特征数据，shape=(BS,embed)
        label: 样本标签数据，shape=(BS,)
        n_samples :样本个数
        n_features：样本的特征维度

    """
    n_samples, n_features = data.shape

    return data, label, n_samples, n_features


color_map = ['r', 'y', 'k', 'g', 'b', 'm', 'c']  # 7个类，准备7种颜色


def plot_embedding_2D(data, label, title):
    """

    """
    x_min, x_max = np.min(data, 0), np.max(data, 0)
    data = (data - x_min) / (x_max - x_min)
    fig = plt.figure()
    for i in range(data.shape[0]):
        plt.plot(data[i, 0], data[i, 1], marker='o', markersize=1, color=color_map[label[i]])
    plt.xticks([])
    plt.yticks([])
    plt.title(title)
    return fig

if __name__ == "__main__":
    model = Siamese()
    # model_path = '../model_data/ep197-loss0.1994-val_loss0.5545-acc0.7448-8738ca79.pth',
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # model.load_state_dict(torch.load('D:\Program Files\JetBrains\PyCharm 2022.1.3\PycharmProjects\Si411\model_data\ep197-loss0.1994-val_loss0.5545-acc0.7448.pth', map_location=device), strict=False)
    #
    # model.eval()
    # example = torch.rand(2, 1, 3, 105, 105)
    # traced_script_module = torch.jit.trace(model, example)
    # torch.jit.save(traced_script_module, "model_cpu.pt")

    image_path = {}
    data_embed_collect = []
    label_collect = [1, 2]

    dirpath = './picture/1/'

    all_images_path = glob.glob(r'./picture/1/*.png')

    img_PIL1 = Image.open(all_images_path[0])
    img_PIL2 = Image.open(all_images_path[1])

    img_PIL3 = Image.open(all_images_path[2])
    img_PIL4 = Image.open(all_images_path[3])

    probability = model.detect_image(img_PIL1, img_PIL2, img_PIL3, img_PIL4)
    print(probability)


    # print('程序运行时间为: %s Seconds' % (end - start))
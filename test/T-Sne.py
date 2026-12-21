import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

color_map = ['r', 'k', 'g']  # 7个类，准备7种颜色

train1 = np.load('data_embed_npy1.npy')
train2 = np.load('data_embed_npy2.npy')
data_embed_collect = []
data_embed_collect.append(train1)
data_embed_collect.append(train2)
data_embed_collect = np.array(data_embed_collect)
labels12 = (1, 2)
n_samples, n_features = data_embed_collect.shape

tsne_2D = TSNE(n_components=2, learning_rate=150, init='pca', random_state=0)
result_2D = tsne_2D.fit_transform(data_embed_collect)
print(result_2D.shape[0])

x_min, x_max = np.min(result_2D, 0), np.max(result_2D, 0)
data = (result_2D - x_min) / (x_max - x_min)
plt.figure()
plt.scatter(result_2D[:, 0], result_2D[:, 1], c=labels12)
# for i in range(data.shape[0]-1):
#     plt.plot(data[i, 0], data[i, 1], marker='o', markersize=5, color=color_map[labels12[i]])
plt.xticks([])
plt.yticks([])
plt.show()
#
# def get_fer_data(data_path1="data_embed_npy1.npy",
#                  data_path2="data_embed_npy2.npy"):
#     """
# 	该函数读取上一步保存的两个npy文件，返回data和label数据
#     Args:
#         data_path:
#         label_path:
#
#     Returns:
#         data: 样本特征数据，shape=(BS,embed)
#         label: 样本标签数据，shape=(BS,)
#         n_samples :样本个数
#         n_features：样本的特征维度
#
#     """
#     data1 = np.load(data_path1)
#     data2 = np.load(data_path2)
#
#     label_collect = (1, 2)
#     data_embed_collect = []
#     data_embed_collect.append(data1)
#     data_embed_collect.append(data2)
#     data_embed_collect = np.array(data_embed_collect)
#
#     # data_embed_npy = torch.cat(data_embed_collect, axis=0).cpu().numpy()
#     # label = torch.cat(label_collect, axis=0).cpu().numpy()
#
#
#     return data_embed_collect, label_collect
#
#
# color_map = ['r', 'y']  # 7个类，准备7种颜色
#
#
# def plot_embedding_2D(data, label, title):
#     """
#
#     """
#
#
#     x_min, x_max = np.min(data, 0), np.max(data, 0)
#     data = (data - x_min) / (x_max - x_min)
#     fig = plt.figure()
#     for i in range(0, 1):
#         plt.plot(data[i, 0], data[i, 1], marker='o', markersize=1, color=color_map[label[i]])
#     plt.xticks([])
#     plt.yticks([])
#     plt.title(title)
#     return fig
#
#
# def main():
#     data, label = get_fer_data()  # 根据自己的路径合理更改
#
#     print('Begining......')
#     np.seterr(divide='ignore', invalid='ignore')
#
#     # 调用t-SNE对高维的data进行降维，得到的2维的result_2D，shape=(samples,2)
#     tsne_2D = TSNE(n_components=2, init='pca', random_state=0)
#     result_2D = tsne_2D.fit_transform(data)
#
#     print('Finished......')
#     fig1 = plot_embedding_2D(result_2D, label, 't-SNE')  # 将二维数据用plt绘制出来
#     fig1.show()
#     # plt.pause(50)
#
#
# if __name__ == '__main__':
#     main()

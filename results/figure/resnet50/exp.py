import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.manifold import TSNE


def get_fer_data(data_path="x132_data_embed_npy.npy",
                 label_path="x132_label_npu.npy"):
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
    data = np.load(data_path)
    label = np.load(label_path)
    n_samples, n_features = data.shape

    return data, label, n_samples, n_features

color_map = ('r', 'y', 'k', 'g', 'b', 'm', 'c')  # 7个类，准备7种颜色
print(color_map[0])

def plot_embedding_2D(data, label, title):
    """

    """

    x_min, x_max = np.min(data, 0), np.max(data, 0)
    data = (data - x_min) / (x_max - x_min)
    nb_classes = 4

    fig = plt.figure()
    for i in range(len(data)):
        plt.plot(data[i, 0], data[i, 1], marker='o', markersize=2, color=plt.cm.Set1(label[i]/ float(nb_classes)))
    plt.xticks([])
    plt.yticks([])
    plt.title(title)
    return fig


def main():
    # d = np.load('x126_data_embed_npy.npy')
    # df = pd.DataFrame(d)
    # df.to_csv("output.csv", index=False)
    data, label, n_samples, n_features = get_fer_data()  # 根据自己的路径合理更改

    print('Begining......')

    # 调用t-SNE对高维的data进行降维，得到的2维的result_2D，shape=(samples,2)
    tsne_2D = TSNE(n_components=2, learning_rate=250, init='pca', random_state=0)
    result_2D = tsne_2D.fit_transform(data)

    print('Finished......')
    fig1 = plot_embedding_2D(result_2D, label, 't-SNE')  # 将二维数据用plt绘制出来
    df = pd.DataFrame(result_2D)
    df1 = pd.DataFrame(label)
    df.to_csv("output132.csv", index=False)
    df1.to_csv("label132.csv", index=False)
    fig1.show()
    # plt.pause(50)


if __name__ == '__main__':
    main()

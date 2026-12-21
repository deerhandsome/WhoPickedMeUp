import os
import cv2

import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

BASE_DATA_FOLDER = "datasets"
TRAin_DATA_FOLDER = "../datasets/dataset-0.2(50-2000)"


def visualize_scatter(data_2d, label_ids, figsize=(20, 20)):
    plt.figure(figsize=figsize)
    plt.grid()

    nb_classes = len(np.unique(label_ids))

    for label_id in np.unique(label_ids):
        plt.scatter(data_2d[np.where(label_ids == label_id), 0],
                    data_2d[np.where(label_ids == label_id), 1],
                    marker='o',
                    color=plt.cm.Set1(label_id / float(nb_classes)),
                    linewidth='1',
                    alpha=0.8,
                    label=id_to_label_dict[label_id])
    plt.legend(loc='best')
    # plt.show()


images = []
labels = []

for class_folder_name in os.listdir(TRAin_DATA_FOLDER):
    class_folder_path = os.path.join(TRAin_DATA_FOLDER, class_folder_name)
    image_names = os.listdir(class_folder_path)
    for i in range(len(image_names)):
        image_path = os.path.join(class_folder_path, image_names[i])

        image = cv2.imread(image_path)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = cv2.resize(image, (45, 45))

        image = image.flatten()

        images.append(image)
        labels.append(class_folder_name)

images = np.array(images)
labels = np.array(labels)

label_to_id_dict = {v: i for i, v in enumerate(np.unique(labels))}
id_to_label_dict = {v: k for k, v in label_to_id_dict.items()}

label_ids = np.array([label_to_id_dict[x] for x in labels])

images_scaled = StandardScaler().fit_transform(images)

pca = PCA(n_components=74)
pca_result = pca.fit_transform(images_scaled)
pca_result.shape

tsne = TSNE(n_components=2, perplexity=10.0)
tsne_result = tsne.fit_transform(pca_result)
tsne_result_scaled = StandardScaler().fit_transform(tsne_result)
print (tsne_result_scaled.shape)
visualize_scatter(tsne_result_scaled, label_ids)

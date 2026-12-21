import os
import warnings
warnings.filterwarnings("ignore")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
from matplotlib import pyplot as plt, ticker
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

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

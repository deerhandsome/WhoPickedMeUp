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

def show_plot(iteration, loss, title):
    plt.figure(figsize=(7, 7))
    plt.plot(iteration, loss)
    plt.title(title, fontsize=20)
    plt.grid(color='aqua', ls='dashdot', lw=0.5)
    plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(10))
    plt.legend(loc='lower right')
    plt.savefig('figure/mobilevit/'+title+'.pdf')
    # plt.ylim([0, 1.01]);

def display_results(labels1, Scores1, labels2, Scores2, epoch, best_acc):
    plt.figure(figsize=(27, 8))
    plt.subplot(1, 2, 1)

    fpr, tpr, _ = roc_curve(labels1, Scores1)
    roc_auc = auc(fpr, tpr)
    fpr2, tpr2, _2 = roc_curve(labels2, Scores2)
    roc_auc2 = auc(fpr2, tpr2)
    lw = 3
    plt.plot(fpr, tpr, color='lightcoral',
             lw=lw, label='Train ROC curve (area = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
    plt.plot(fpr2, tpr2, color='darkorange',
             lw=lw, label='ROC curve (area = %0.2f)' % roc_auc2)
    plt.grid(color='aqua', ls='dashdot', lw=0.5)
    plt.xlim([0.0, 1.05])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=15)
    plt.ylabel('True Positive Rate', fontsize=15)
    plt.yticks(np.arange(0, 1.01, 0.1))
    plt.xticks(np.arange(0, 1.01, 0.1))
    plt.title('Receiver operating characteristic example', fontsize=20)
    plt.legend(loc="lower right")

    plt.subplot(1, 2, 2)

    precision, recall, _ = precision_recall_curve(labels1, Scores1)
    # average_precision值的计算
    PRC = average_precision_score(labels1, Scores1)
    precision2, recall2, _2 = precision_recall_curve(labels2, Scores2)
    # average_precision值的计算
    PRC2 = average_precision_score(labels2, Scores2)
    # PRC曲线绘制
    plt.title('PR curves', fontsize=20)
    plt.xlabel('Recall', fontsize=15)
    plt.ylabel('Precision', fontsize=15)
    # plt.xlim([-0.05, 1.05])
    # plt.ylim([-0.05, 1.05])
    # plt.yticks(np.arange(0, 1.01, 0.1))
    plt.xticks(np.arange(0, 1.01, 0.1))
    plt.step(recall, precision, color='lightcoral', label=' (Train PRC={:.4f})'.format(PRC))
    plt.step(recall2, precision2, color='b', label=' (PRC={:.4f})'.format(PRC2))
    plt.plot([0, 1], [1, 0], color='m', linestyle='--')

    plt.grid(color='aqua', ls='dashdot', lw=0.5)
    plt.legend(loc='lower right')
    plt.savefig('figure/mobilevit/x%03d-acc%.4f.pdf' % ((epoch + 1), best_acc), bbox_inches="tight")


import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib import pyplot as plt, ticker, rcParams
from torch import optim
from tqdm import tqdm
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, \
    classification_report, precision_recall_curve, average_precision_score, roc_curve, auc, plot_precision_recall_curve

rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Arial']


def get_lr(op):
    for param_group in op.param_groups:
        return param_group['lr']


def show_plot(iteration, loss, title, model_name):
    plt.figure(figsize=(10, 10))
    plt.plot(iteration, loss, lw=3)
    plt.title(title, fontsize=20)
    # plt.grid(color='aqua', ls='dashdot', lw=0.5)
    plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(20))
    plt.legend(loc='lower right')
    plt.savefig('utils/result/' + model_name + '/figure/' + title + '.pdf')
    # plt.ylim([0, 1.01]);


def calculate_far_frr(similarity, labels, threshold):
    FAR = []
    FRR = []
    for th in threshold:
        result_list = np.array(similarity)
        result_list = np.where(result_list > th, 1, 0)
        TP = np.sum(np.logical_and(np.equal(labels, 1), np.equal(result_list, 1)))
        FP = np.sum(np.logical_and(np.equal(labels, 0), np.equal(result_list, 1)))
        TN = np.sum(np.logical_and(np.equal(labels, 0), np.equal(result_list, 0)))
        FN = np.sum(np.logical_and(np.equal(labels, 1), np.equal(result_list, 0)))
        far = FP / (FP + TN)
        frr = FN / (FN + TP)
        FAR.append(far)
        FRR.append(frr)
    return FAR, FRR


def display_results(labels, Scores, epoch, train_acc, best_acc, model_name, data_embed_npy, label_npu):
    plt.figure(figsize=(30, 8))
    plt.subplot(1, 3, 1)
    plt.subplots_adjust(wspace=0.1)
    fpr, tpr, _ = roc_curve(labels, Scores)
    roc_auc = auc(fpr, tpr)
    lw = 3
    plt.plot(fpr, tpr, color='lightcoral',
             lw=lw, label='ROC curve (area = %0.4f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
    plt.grid(color='aqua', ls='dashdot', lw=0.5)
    plt.xlim([0.0, 1.05])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=15)
    plt.ylabel('True Positive Rate', fontsize=15)
    plt.yticks(np.arange(0, 1.01, 0.1))
    plt.xticks(np.arange(0, 1.01, 0.1))
    plt.title('Receiver operating characteristic example', fontsize=20)
    plt.legend(loc="lower right")

    plt.subplot(1, 3, 2)
    list_length = len(Scores)
    thresholds = np.linspace(0, 1, num=list_length)
    # 计算每个阈值下的FAR和FRR
    far, frr = calculate_far_frr(Scores, labels, thresholds)
    # 画图
    plt.plot(thresholds, far, label='FAR')
    plt.plot(thresholds, frr, label='FRR')
    plt.xlabel('Threshold')
    plt.ylabel('Rate')
    plt.title('FAR/FRR vs. Threshold')
    plt.legend(loc="lower right")

    plt.subplot(1, 3, 3)
    precision, recall, _2 = precision_recall_curve(labels, Scores)
    # average_precision值的计算
    PRC = average_precision_score(labels, Scores)
    # PRC曲线绘制
    plt.title('PR curves', fontsize=20)
    plt.xlabel('Recall', fontsize=15)
    plt.ylabel('Precision', fontsize=15)
    plt.xlim([-0.05, 1.05])
    plt.ylim([0.4, 1.05])
    # plt.yticks(np.arange(0, 1.01, 0.1))
    # plt.xticks(np.arange(0, 1.01, 0.1))
    plt.step(recall, precision, color='lightcoral', linewidth=3, label=' (PRC={:.4f})'.format(PRC))
    plt.plot([0, 1], [1, 0], color='m', linestyle='--')
    plt.grid(color='aqua', ls='dashdot', lw=0.5)
    plt.legend(loc='lower right')
    plt.savefig('utils/result/' + model_name + '/figure/x%03d-tr%.4f-va%.4f.pdf' % ((epoch + 1), train_acc, best_acc),
                bbox_inches="tight")
    data = {'labels': labels, 'Scores': Scores, 'fpr': fpr, 'tpr': tpr, '_': _, 'far': far, 'frr': frr, '_2': _2,
            'precision': precision, 'recall': recall, 'data_embed_collect':data_embed_npy, 'label_collect':label_npu}
    df = pd.DataFrame(pd.DataFrame.from_dict(data, orient='index').values.T, columns=list(data.keys()))
    df.to_csv('utils/result/' + model_name + '/curve/x%03d-training_curve.csv' % (epoch + 1), index=False)


    np.save('utils/result/'+ model_name +'/pca/x%03d-data_embed_npy.npy'% (epoch + 1), data_embed_npy)
    np.save('utils/result/'+ model_name +'/pca/x%03d-label_npu.npy'% (epoch + 1), label_npu)

def fit_one_epoch(model_train, model, loss, optimizer, Init_epoch, epoch_step, epoch_step_val, gen, gen_val,
                  Freeze_epoch, cuda, model_name):
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.96)
    counter = []
    loss_history = []
    loss_history_val = []
    acc_history = []
    acc_history_val = []
    best_acc = 0
    for epoch in range(Init_epoch, Freeze_epoch):
        total_loss = 0
        total_accuracy = 0

        val_loss = 0
        val_total_accuracy = 0

        Train_Scores = []
        Train_Labels = []

        Train_pred = []

        data_embed_collect = []
        label_collect = []

        threshold = 0.7

        print('Start Train')
        model_train.train()

        with tqdm(total=epoch_step, desc=f'Epoch {epoch + 1}/{Freeze_epoch}', postfix=dict, mininterval=0.3) as pbar:
            for iteration, batch in enumerate(gen):
                if iteration >= epoch_step:
                    break
                images, targets = batch[0], batch[1]
                with torch.no_grad():
                    if cuda:
                        images = torch.from_numpy(images).type(torch.FloatTensor).cuda()
                        targets = torch.from_numpy(targets).type(torch.FloatTensor).cuda()
                    else:
                        images = torch.from_numpy(images).type(torch.FloatTensor)
                        targets = torch.from_numpy(targets).type(torch.FloatTensor)

                optimizer.zero_grad()
                pca, model_outputs = model_train(images)
                train_scores = nn.Sigmoid()(model_outputs)
                output = loss(train_scores, targets)
                output.backward()
                optimizer.step()

                with torch.no_grad():
                    # y_train_pred = torch.where(train_scores > threshold, one, zero)
                    # y_train_pred = torch.round(train_scores)
                    zero = torch.zeros_like(train_scores)
                    one = torch.ones_like(train_scores)
                    y_train_pred = torch.where(train_scores > threshold, one, zero)
                    equal = torch.eq(y_train_pred, targets)
                    accuracy = torch.mean(equal.float())

                    Train_pred.append(y_train_pred.cpu().numpy())
                    Train_Scores.append(train_scores.cpu().numpy())
                    Train_Labels.append(targets.cpu().numpy())

                    data_embed_collect.append(pca)
                    label_collect.append(targets)

                total_loss += output.item()
                total_accuracy += accuracy.item()

                pbar.set_postfix(**{'total_loss': total_loss / (iteration + 1),
                                    'acc': total_accuracy / (iteration + 1),
                                    'lr': get_lr(optimizer)})
                pbar.update(1)
            loss_history.append(total_loss / (iteration + 1))
            acc_history.append(total_accuracy / (iteration + 1))
        print('Finish Train')
        train_acc = total_accuracy / (iteration + 1)

        model_train.eval()
        print('Start Validation')

        with tqdm(total=epoch_step_val, desc=f'Epoch {epoch + 1}/{Freeze_epoch}', postfix=dict,
                  mininterval=0.3) as pbar:
            for iteration, batch in enumerate(gen_val):
                if iteration >= epoch_step_val:
                    break
                images_val, targets_val = batch[0], batch[1]

                with torch.no_grad():
                    if cuda:
                        images_val = torch.from_numpy(images_val).type(torch.FloatTensor).cuda()
                        targets_val = torch.from_numpy(targets_val).type(torch.FloatTensor).cuda()
                    else:
                        images_val = torch.from_numpy(images_val).type(torch.FloatTensor)
                        targets_val = torch.from_numpy(targets_val).type(torch.FloatTensor)
                    pca2, modelval_output = model_train(images_val)
                    val_scores = nn.Sigmoid()(modelval_output)
                    output = loss(val_scores, targets_val)

                    optimizer.zero_grad()
                    # y_pred = torch.round(val_scores)
                    zero = torch.zeros_like(val_scores)
                    one = torch.ones_like(val_scores)
                    y_pred = torch.where(val_scores > threshold, one, zero)
                    equal = torch.eq(y_pred, targets_val)
                    accuracy = torch.mean(equal.float())

                val_loss += output.item()
                val_total_accuracy += accuracy.item()

                pbar.set_postfix(**{'val_loss': val_loss / (iteration + 1),
                                    'acc': val_total_accuracy / (iteration + 1)})
                pbar.update(1)
            loss_history_val.append(val_loss / (iteration + 1))
            acc_history_val.append(val_total_accuracy / (iteration + 1))
            val_acc = val_total_accuracy / (iteration + 1)
        print('Finish Validation')

        # 展示结果
        labels = list(np.array(Train_Labels).flatten())
        Y_pred = list(np.array(Train_pred).flatten())
        Scores = list(np.array(Train_Scores).flatten())

        TP = np.sum(np.logical_and(np.equal(labels, 1), np.equal(Y_pred, 1)))
        FP = np.sum(np.logical_and(np.equal(labels, 0), np.equal(Y_pred, 1)))
        TN = np.sum(np.logical_and(np.equal(labels, 0), np.equal(Y_pred, 0)))
        FN = np.sum(np.logical_and(np.equal(labels, 1), np.equal(Y_pred, 0)))
        # print(TP, FP, TN, FN)

        print('Epoch:' + str(epoch + 1) + '/' + str(Freeze_epoch))
        print('Train Loss: %.4f || Val Loss: %.4f ' % (total_loss / epoch_step, val_loss / epoch_step_val))
        print('FAR: %.4f || FRR: %.4f' % (FP / (FP + TN), FN / (FN + TP)))
        print('Accuracy:', accuracy_score(labels, Y_pred))
        print('F1 score:', f1_score(labels, Y_pred, average='binary'))
        print('Recall:', recall_score(labels, Y_pred, average='binary'))
        print('Precision:', precision_score(labels, Y_pred, average='binary'))
        print('classification report:\n', classification_report(labels, Y_pred))
        print('confussion matrix:\n', confusion_matrix(labels, Y_pred))

        # 画ROC和PRC曲线图
        data_embed_npy = torch.cat(data_embed_collect, axis=0).cpu().detach().numpy()
        label_npu = torch.cat(label_collect, axis=0).cpu().detach().numpy()
        display_results(labels, Scores, epoch, train_acc, best_acc, model_name, data_embed_npy, label_npu)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(),
                       'utils/result/' + model_name + '/logs/ep%03d-loss%.4f-val_loss%.4f-acc%.4f.pth' % (
                           (epoch + 1), total_loss / epoch_step, val_loss / epoch_step_val, best_acc))
        counter.append(epoch)
        lr_scheduler.step()

    show_plot(counter, loss_history, "train-loss", model_name)
    show_plot(counter, acc_history, "train-acc", model_name)
    show_plot(counter, loss_history_val, "val-loss", model_name)
    show_plot(counter, acc_history_val, "val-acc", model_name)

    df = pd.DataFrame({'counter': counter, 'loss_history': loss_history, 'acc_history': acc_history
                          , 'loss_history_val': loss_history_val, 'acc_history_val': acc_history_val})
    df.to_csv('utils/result/' + model_name + '/training_data.csv', index=False)


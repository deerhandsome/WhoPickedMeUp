import os
import re

import pandas as pd  # 获取文件夹下的所有文件名
import math
from matplotlib import pyplot as plt, ticker
from matplotlib_inline.config import InlineBackend
from tqdm import tqdm


# -----获取文件夹中所有的Excel文件名-----#
base_path = 'orginal-dataset/'  # 输入文件夹路径
subfolders = [f.path + '/' for f in os.scandir(base_path) if f.is_dir()]

index = 0
for subfolder in subfolders:
    index = index + 1
    folders = [f.path for f in os.scandir(subfolder) if f.is_dir()]
    for folder in folders:
        index2 = 0
        index3 = 40
        for root, dirs, files in os.walk(folder):  # files是文件夹里所有的文件名
            for i in range(len(files)):
                files[i] = files[i]
        files.sort()  # 文件名排序
        for i in range(len(files)):
            file_path = folder + '/' + files[i]  # 获取目标Excel的路径

            result = re.match(".*\((.*)\).*", files[i])
            start = float(result.group(1))
            if folder == folders[0]:
                start = start * 1000 + 200
            if folder == folders[1]:
                start = start * 1000 + 200
            end = start + 1200
            print("正在画第", folder)
            raw_data = pd.read_excel(file_path, sheet_name=None, header=None, skiprows=1)  # 获取该路径下，Excel里面所有的数据
            sheet_names = list(raw_data.keys())  # 获取所有表格名
            target_sheet_data_1 = raw_data[sheet_names[2]]  # 获取表格3的数据
            target_sheet_data_2 = raw_data[sheet_names[1]]  # 获取表格2的数据
            target_sheet_data_3 = raw_data[sheet_names[3]]  # 获取表格4的数据

            # noinspection DuplicatedCode 线性加速度计
            df1 = pd.DataFrame(target_sheet_data_1)
            acceleration_time = df1.values[0:len(target_sheet_data_1), 0] * 1000  # 得到的为数组类型
            df1 = df1.ewm(alpha=0.2).mean()  # 去噪
            acceleration_x = df1.values[0:len(target_sheet_data_1), 1]
            acceleration_y = df1.values[0:len(target_sheet_data_1), 2]
            acceleration_z = df1.values[0:len(target_sheet_data_1), 3]
            acceleration = [0 for i in range(len(acceleration_time))]
            for j in range(len(acceleration_time)):
                acceleration[j] = math.sqrt(
                    pow(acceleration_x[j], 2) + pow(acceleration_y[j], 2) + pow(acceleration_z[j], 2))
            # noinspection DuplicatedCode 陀螺仪
            df2 = pd.DataFrame(target_sheet_data_2)
            gyroscope_time = df2.values[0:len(target_sheet_data_2), 0] * 1000
            df2 = df2.ewm(alpha=0.2).mean()  # 去噪
            gyroscope_x = df2.values[0:len(target_sheet_data_2), 1]
            gyroscope_y = df2.values[0:len(target_sheet_data_2), 2]
            gyroscope_z = df2.values[0:len(target_sheet_data_2), 3]
            gyroscope = [0 for i in range(len(gyroscope_time))]
            for j in range(len(gyroscope_time)):
                gyroscope[j] = math.sqrt(pow(gyroscope_x[j], 2) + pow(gyroscope_y[j], 2) + pow(gyroscope_z[j], 2))
            # noinspection DuplicatedCode 磁力计
            df3 = pd.DataFrame(target_sheet_data_3)
            megnetometer_time = df3.values[0:len(target_sheet_data_3), 0] * 1000
            df3 = df3.ewm(alpha=0.2).mean()  # 去噪
            megnetometer_x = df3.values[0:len(target_sheet_data_3), 1]
            megnetometer_y = df3.values[0:len(target_sheet_data_3), 2]
            megnetometer_z = df3.values[0:len(target_sheet_data_3), 3]
            megnetometer = [0 for i in range(len(megnetometer_time))]
            for j in range(len(megnetometer_time)):
                megnetometer[j] = math.sqrt(pow(megnetometer_x[j], 2) + pow(megnetometer_y[j], 2) + pow(megnetometer_z[j], 2))

            # -----开始画图-----#
            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex = True, figsize=(20, 20))
            plt.subplots_adjust(hspace=0.1, left=0.05, right=0.95, bottom=0.05, top=0.95,)
            plt.xlim((start, end))  # 设置X轴的范围
            plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(250))

            # ax1.spines['right'].set_visible(False)
            # ax1.spines['top'].set_visible(False)
            # ax1.spines['bottom'].set_linewidth('2')  # 设置边框线宽为2.0
            bwith = 2  # 边框宽度设置
            ax1.spines['bottom'].set_linewidth(bwith)  # 图框下边
            ax1.spines['left'].set_linewidth(bwith)  # 图框左边
            ax1.spines['top'].set_linewidth(bwith)  # 图框上边
            ax1.spines['right'].set_linewidth(bwith)  # 图框右边
            ax1.set(xticks=[], yticks=[])
            # ax1.axis('off')  # 取消所有边框
            ax1.plot(acceleration_time, acceleration, label=u"acceleration", linewidth=6)
            # ax1.legend()

            # ax2.spines['right'].set_visible(False)
            # ax2.spines['top'].set_visible(False)
            # ax2.spines['bottom'].set_linewidth('2')  # 设置边框线宽为2.0
            ax2.spines['bottom'].set_linewidth(bwith)  # 图框下边
            ax2.spines['left'].set_linewidth(bwith)  # 图框左边
            ax2.spines['top'].set_linewidth(bwith)  # 图框上边
            ax2.spines['right'].set_linewidth(bwith)  # 图框右边
            ax2.tick_params(axis='y', labelsize=20)
            ax2.set(xticks=[], yticks=[])
            # ax1.axis('off')  # 取消所有边框
            ax2.plot(gyroscope_time, gyroscope, label=u"gyroscope", linewidth=6)
            # ax2.legend()

            ax3.spines['bottom'].set_linewidth(bwith)  # 图框下边
            ax3.spines['left'].set_linewidth(bwith)  # 图框左边
            ax3.spines['top'].set_linewidth(bwith)  # 图框上边
            ax3.spines['right'].set_linewidth(bwith)  # 图框右边
            ax3.tick_params(axis='y', labelsize=20)
            ax3.set(xticks=[], yticks=[])
            # ax1.axis('off')  # 取消所有边框
            ax3.plot(megnetometer_time, megnetometer, label=u"gyroscope", linewidth=6)

            # if folder==folders[0]:
            #     figure_save_path = "./datasets/" + '{}'.format(index) + 'dynamic'
            # if folder==folders[1]:
            #     figure_save_path = "./datasets/" + '{}'.format(index) + 'static'
            if folder == folders[0]:
                index2 = index2 + 1
                figure_save_path = "./datasets/" + '{}'.format(index)
                if not os.path.exists(figure_save_path):
                    os.makedirs(figure_save_path)  # 如果不存在目录figure_save_path，则创建
                plt.savefig(os.path.join(figure_save_path, '{}'.format(index2) + '.png'),
                            dpi=100)  # 第一个是指存储路径，第二个是图片名字
            if folder == folders[1]:
                index3 = index3 + 1
                figure_save_path = "./datasets/" + '{}'.format(index)
                if not os.path.exists(figure_save_path):
                    os.makedirs(figure_save_path)  # 如果不存在目录figure_save_path，则创建
                plt.savefig(os.path.join(figure_save_path, '{}'.format(index3) + '.png'),
                            dpi=100)  # 第一个是指存储路径，第二个是图片名字
            # plt.show()

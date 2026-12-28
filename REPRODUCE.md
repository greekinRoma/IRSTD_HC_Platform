# SGBD-Net 论文数据复现：NUDT-SIRST 与 IRSTD-1K

[模型定义](model/SDecNet/segmentation.py) 与两份 best.pth.tar 来自提交 9bfa7cff756e9996858b0f8419ba74d69df29566。四层 shifts 均为 [1, 2, 3]。以下复现的是保存权重的测试集推理和历史预测的 mIoU 复算，不涉及重新训练或八种子 Tail-50。

## 运行

在 IRSTD_HC_Platform 项目根目录，使用本机已验证的 CUDA 环境：

```bash
/home/greekinroma/miniconda3/envs/torch_cuda/bin/python -B github_versions/weights_9bfa7cf/reproduce.py --data data --history result
```

单独复制本目录时，在相同 CUDA 环境中运行：

```bash
python -B reproduce.py --data /path/to/data --history /path/to/result
```

- data 下放 NUDT-SIRST 和 IRSTD-1K，每个目录保留 images/、masks/ 和 img_idx/test_数据集名.txt。使用原始测试划分，不重新划分。
- [复现入口](reproduce.py) 校验本目录 best_ckpt/数据集名/best.pth.tar 的 SHA-256，严格加载权重，使用原版数据加载器、eval 模式和 batch size 1，不覆盖历史预测。旧 test_best.py 默认查找 SDecNet.pth.tar，文件名与本次归档不符。
- 要复算历史记录，需保留 result/数据集名/mat/SDecNet/图片ID.mat，其中 T 是概率图。无这些文件也能评估权重；历史文件不齐时对应历史分数为 null。
- [mIoU 算法](evaluation/mIoU.py)：裁到原图大小，概率严格大于 0.5 记为前景，全测试集累计交集除以累计并集。不要取各图 IoU 的算术平均。

## 核对结果

| 数据集 | 测试图 | 权重 epoch | 重新推理 mIoU | 历史预测复算 mIoU | 差值（百分点） |
|---|---:|---:|---:|---:|---:|
| [NUDT-SIRST](NUDT-SIRST_reproduction.json) | 664 | 207 | 95.1229% | 95.1094% | +0.0135 |
| [IRSTD-1K](IRSTD-1K_reproduction.json) | 201 | 206 | 72.1084% | 70.0899% | +2.0185 |

每次运行会更新上表链接的两个 JSON。pixacc_miou 和 history_pixacc_miou 分别为新推理和历史复算的 [pixAcc, mIoU]，第二项乘 100 即表中百分数。history_count 应等于测试图数。

两次完整推理的 mIoU 一致。历史复算与项目 2026-02-12 的测试日志吻合，但新旧二值掩膜完全相同的图仅 339/664 和 18/201。不能把历史分数说成当前权重精确复现的分数。尚未核对论文原表；Pd、Fa、AUC 也未在此脚本中复测。

## 原始训练架构与从头训练

保留提交 9bfa7cf 的 [train.py](train.py)、[Net 封装](net.py)、[SGBD-Net 编解码器](model/SDecNet/segmentation.py)、[SGDM](model/SDecNet/FDecM/SDecM.py)、[损失函数](loss.py)、[训练数据与增强](utils/datasets.py)、[优化器](utils/utils.py) 和 [评测代码](evaluation/)。训练不依赖主线 V2 模型。

原版训练脚本从工作目录读取 ./data，未使用 --dataset_dir。准备好两个数据集的训练和测试划分后，在项目根目录运行以下命令。每条命令独立启动一次训练，输出到新的空目录，避免覆盖已有实验：

```bash
PYTHON=/home/greekinroma/miniconda3/envs/torch_cuda/bin/python
ARCHIVE=github_versions/weights_9bfa7cf
"$PYTHON" -B "$ARCHIVE/train.py" --model_names SGBDNet --dataset_names NUDT-SIRST --batchSize 4 --seed 42 --save "$ARCHIVE/runs/nudt_01"
"$PYTHON" -B "$ARCHIVE/train.py" --model_names SGBDNet --dataset_names IRSTD-1K --batchSize 4 --seed 42 --save "$ARCHIVE/runs/irstd_01"
```

原脚本默认使用 SoftIoULoss、Adam（初始学习率 0.0005）、MultiStepLR（200、300 轮乘 0.1）。Adam 分支会覆盖 --nEpochs，实际训练 400 轮。第 202 轮起每轮在测试集评估并保存编号权重，路径为 --save 指定目录下的 数据集名/SGBDNet/轮次.pth.tar。不会自动替换归档 best.pth.tar。此为历史流程；独立泛化评估应另设验证集选择权重。

验证范围：两个数据集分别以 batch size 4 运行原始模型、数据加载器和损失函数，均完成一次 CUDA 前向、反向和 Adam 参数更新。没有执行完整 400 轮训练。原版 net.py 会导入其他对比模型，完整入口还需要满足原仓库依赖，见 [requirements.txt](requirements.txt)。脚本默认参数不能证明当年使用的全部训练设置。

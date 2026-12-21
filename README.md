# WhoPickedMeUp

**Who Picked Me Up? Bounded Pickup-to-Unlock Verification for Smartphones Using Behavioral Biometrics**

Python source code for training and evaluating Siamese networks.

The training scripts in the repository root cover MobileNetV3, ResNet-50, ShuffleNet and VGG16. Network definitions are in `nets/`, data loading is in `dataloder/`, and prediction scripts are in `test/`.

This release contains source code only. Datasets, trained weights and experiment outputs are excluded. Before running a script, check its dataset and checkpoint paths and CUDA settings. For example, `train_resnet50.py` expects data under `./datasets/datasets2_224/` by default.


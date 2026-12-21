from torchsummary import summary
from torchvision import datasets, models, transforms

model = models.resnet18(pretrained=True)
del model.fc
print(model)
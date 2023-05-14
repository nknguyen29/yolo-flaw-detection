import os
import torch
from torchvision import models
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from sklearn.metrics import precision_score, recall_score, f1_score
from ultralytics import YOLO
# Define the transforms to apply to the input images
transforms = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)

dataset = datasets.ImageFolder("./data/psycle-yolo-v2/Images", transform=transforms)

model = models.resnet50(pretrained=True)
# model.fc = nn.Linear(512, 2)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)

model.load_state_dict(torch.load("./output/resnet50_multiple_epoch3.pth"))
model.eval()

y_pred = []
y_true = [] 
for image, cls in dataset:
    y_true.append(cls)
    output = model(image.unsqueeze(0))
    pred = torch.sign(output[0])[1].item()
    if pred == -1:
        pred = 0
    y_pred.append(pred)
    

print(f"{precision_score(y_true, y_pred)=}")
print(recall_score(y_true, y_pred))
print(f1_score(y_true, y_pred))


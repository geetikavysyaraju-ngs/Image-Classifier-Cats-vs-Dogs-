import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CNN Model
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3)
        self.conv2 = nn.Conv2d(16, 32, 3)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 14 * 14, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

# Load model
model = CNN().to(device)
model.load_state_dict(
    torch.load("cat_dog_model.pth", map_location=device)
)
model.eval()

# Same transform as training
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

# Load image
img = Image.open("test.jpg").convert("RGB")
img = transform(img).unsqueeze(0).to(device)

# Prediction
with torch.no_grad():
    output = model(img)
    probs = torch.softmax(output, dim=1)
    _, pred = torch.max(probs, 1)

label = "Cat 🐱" if pred.item() == 0 else "Dog 🐶"
confidence = probs[0][pred.item()] * 100

print(f"Prediction: {label}")
print(f"Confidence: {confidence:.2f}%")

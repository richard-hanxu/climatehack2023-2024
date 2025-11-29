import torch
import torch.nn as nn
import torch.functional as F
from torchinfo import summary

class SatImgAutoEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        # Encoder
        self.conv1 = nn.Conv2d(in_channels=4, out_channels=12, kernel_size=3)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.ln1 = nn.LayerNorm((12, 63, 63))
        self.conv2 = nn.Conv2d(in_channels=12, out_channels=24, kernel_size=3)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.ln2 = nn.LayerNorm((24, 30, 30))
        
        self.flatten = nn.Flatten()

        self.linear1 = nn.Linear(24 * 30 * 30, 4096)
        self.linear2 = nn.Linear(4096, 1024)
        self.linear3 = nn.Linear(1024, 4096)
        self.linear4 = nn.Linear(4096, 30 * 30 * 24)

        self.unflatten = nn.Unflatten(1, (24, 30, 30))

        # Decoder (transposed convolutions)
        conv3_kernel = 63 - (30 - 1) * 2
        self.conv3 = nn.ConvTranspose2d(in_channels=24, out_channels=12, kernel_size=conv3_kernel, stride=2)
        self.ln3 = nn.LayerNorm((12, 63, 63))
        conv4_kernel = 128 - (63 - 1) * 2
        self.conv4 = nn.ConvTranspose2d(in_channels=12, out_channels=4, kernel_size=conv4_kernel, stride=2)

    def forward(self, features):
        x = torch.relu(self.ln1(self.pool1(self.conv1(features)))) # 12 x 63 x 63
        x = torch.relu(self.ln2(self.pool2(self.conv2(x)))) # 24 x 30 x 30
        x = self.flatten(x)
        x = torch.relu(self.linear1(x))
        x = torch.relu(self.linear2(x))
        x = torch.relu(self.linear3(x))
        x = torch.relu(self.linear4(x))
        print(x.shape)
        x = self.unflatten(x)

        x = torch.relu(self.ln3(self.conv3(x))) # 12 x 63 x 63
        x = torch.sigmoid(self.conv4(x)) # 6 x 128 x 128
        return x

if __name__ == "__main__":
    torch.cuda.empty_cache()
    model = SatImgAutoEncoder()
    summary(model, input_size=(1, 4, 128, 128))
    # summary(model, input_size=(1, 4, 128, 128), device="cuda")
    


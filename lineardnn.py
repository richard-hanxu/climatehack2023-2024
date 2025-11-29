import torch
import torch.nn as nn
from torchinfo import summary

from satimg_encoder import SatImgAutoEncoder

class LinearDNN(nn.Module):
    def __init__(self, device, satimg_encoder_path=None):
        super(LinearDNN, self).__init__()
        self.satimg_encoder = nn.DataParallel(SatImgAutoEncoder())
        if satimg_encoder_path is not None:
            self.satimg_encoder.load_state_dict(torch.load(satimg_encoder_path,  map_location=torch.device(device)))
            self.satimg_encoder = nn.Sequential(
                self.satimg_encoder.module.conv1,
                self.satimg_encoder.module.pool1,
                self.satimg_encoder.module.ln1,
                self.satimg_encoder.module.conv2,
                self.satimg_encoder.module.pool2,
                self.satimg_encoder.module.ln2,
                self.satimg_encoder.module.flatten,
                self.satimg_encoder.module.linear1,
                self.satimg_encoder.module.linear2,
            )
        # Freeze the encoder
        for param in self.satimg_encoder.parameters():
            param.requires_grad = False
        print(self.satimg_encoder)
        # Only take the encoder part
        self.fc1 = nn.Linear(1025, 256)  # First hidden layer
        self.fc2 = nn.Linear(256, 64)     # Output layer
        self.fc3 = nn.Linear(64, 1)     # Output layer

    def forward(self, features, pv):
        x = self.satimg_encoder(features)
        x = torch.cat((x, pv), dim=1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x

if __name__ == '__main__':
    device = 'cpu'
    model = LinearDNN(device, 'pretrained_encoder/epoch_1_tc_2275_final.pt')
    print('loaded')
    features = torch.randn(12, 4, 128, 128)
    pv = torch.randn(12, 1)
    y = model(features, pv)
    print(y.shape)
    # Save the model
    torch.save(model.state_dict(), 'pretrained_dnn/test.pt')
    # summary(model, input_size=(1, 4, 128, 128))
import torch
import torch.nn as nn
from torchinfo import summary

class MAE_Linear(nn.Module):
    """
        Lightweight model that is applied to each month
    """
    def __init__(self):
        super(MAE_Linear, self).__init__()

        # Separate convolution applied on each weather variable
        # 128x128 image becomes 2x2
        self.maxpool1 = nn.MaxPool2d((16, 16), 16)
        self.conv1 = nn.Conv2d(2, 1, 2, 2)
        self.avgpool1 = nn.AvgPool2d((2, 2), 2)
        self.flatten1 = nn.Flatten()

        self.maxpool2 = nn.MaxPool2d((16, 16), 16)
        self.conv2 = nn.Conv2d(2, 1, 2, 2)
        self.avgpool2 = nn.AvgPool2d((2, 2), 2)
        self.flatten2 = nn.Flatten()

        self.maxpool3 = nn.MaxPool2d((16, 16), 16)
        self.conv3 = nn.Conv2d(2, 1, 2, 2)
        self.avgpool3 = nn.AvgPool2d((2, 2), 2)
        self.flatten3 = nn.Flatten()

        # Linear layers include parameters for:
        # Cyclic Encoding; Month, Day, Hour, Minute (4)
        # Raw Deviation from first hour (12)
        # MAE Deviation from first hour (12)
        # Flattened Weather Variables (4 x 3 = 16)
        self.linear_hour1 = nn.Sequential(
            nn.Linear(4 + 12 + 12 + 12, 96),
            nn.ReLU(),
            nn.Linear(96, 48),
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, 12)
        )

        self.linear_hour2 = nn.Sequential(
            nn.Linear(4 + 12 + 12 + 12, 96),
            nn.ReLU(),
            nn.Linear(96, 48),
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, 12)
        )

        self.linear_hour3 = nn.Sequential(
            nn.Linear(4 + 12 + 12 + 12, 96),
            nn.ReLU(),
            nn.Linear(96, 48),
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, 12)
        )

        self.linear_hour4 = nn.Sequential(
            nn.Linear(4 + 12 + 12 + 12, 96),
            nn.ReLU(),
            nn.Linear(96, 48),
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, 12),
            nn.Sigmoid(),
        )

    def forward(self, time_encoding, mae_deviation, pv_difference, aswdir, aswdifd, clct):
        """
            time_encoding: (x, 4, 4)
            mae_deviation: (x, 12)
            pv_difference: (x, 12)
            all_weather_variables: (x, 6, 128, 128)
        """
        print(aswdir.shape, aswdifd.shape, clct.shape)
        linear_layers = [self.linear_hour1, self.linear_hour2, self.linear_hour3, self.linear_hour4]
        outputs = []
        for i in range(1, 5):
            current_aswdir = aswdir[:, i:i+2, :, :]
            current_aswdifd = aswdifd[:, i:i+2, :, :]
            current_clct = clct[:, i:i+2, :, :]

            x_aswdir = self.maxpool1(current_aswdir)
            x_aswdir = self.conv1(x_aswdir)
            x_aswdir = self.avgpool1(x_aswdir)
            x_aswdir = self.flatten1(x_aswdir)

            x_aswdifd = self.maxpool2(current_aswdifd)
            x_aswdifd = self.conv2(x_aswdifd)
            x_aswdifd = self.avgpool2(x_aswdifd)
            x_aswdifd = self.flatten2(x_aswdifd)
            
            x_clct = self.maxpool3(current_clct)
            x_clct = self.conv3(x_clct)
            x_clct = self.avgpool3(x_clct)
            x_clct = self.flatten3(x_clct)
            combined_features = torch.cat([x_aswdir, 
                                           x_aswdifd, 
                                           x_clct, 
                                           mae_deviation, 
                                           pv_difference, 
                                           time_encoding[:, i - 1]], dim=1)
            outputs.append(linear_layers[i-1](combined_features))
        return torch.cat(outputs, dim=1)

if __name__ == "__main__":
    model = MAE_Linear()
    # summary(test, input_data=[(1, 4, 4), (1, 12), (1, 12), (1, 6, 128, 128), (1, 6, 128, 128), (1, 6, 128, 128)])
    test1 = torch.rand(1, 6, 128, 128)
    test2 = torch.rand(1, 6, 128, 128)
    test3 = torch.rand(1, 6, 128, 128)
    print(model(torch.rand(1, 4, 4), torch.rand(1, 12), torch.rand(1, 12), test1, test2, test3).shape)


        








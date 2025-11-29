import argparse
import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset
from torchinfo import summary
from tqdm import tqdm
import time

from iterdataset import IterDataset
from satimg_encoder import SatImgAutoEncoder
from lineardnn import LinearDNN

NUM_EPOCHS = 3
BATCH_SIZE = 16

def main(args):
    months = args["months"]
    years = args["years"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.DataParallel(LinearDNN(device=device, satimg_encoder_path=args["encoder_path"])).to(device)
    if not args["dnn_path"] is None:
        print(f'Loading from {args["dnn_path"]}')
        model.load_state_dict(torch.load(args["dnn_path"], map_location=torch.device(device)))
        print('Loaded from DataParallel')
    else:
        print('No DNN path provided')

    os.makedirs('runs/linear_dnn', exist_ok=True)

    criterion = nn.MSELoss()
    optimiser = optim.Adam(model.parameters(), lr=1e-3)

    train_running_loss = 0.0
    train_count = 0
    train_performance = []
    val_performance = []

    for epoch in range(NUM_EPOCHS):
        for y in years:
            for m in months:
                print(f'Training on year {y} month {m}')
                train_dataset = IterDataset(month=m, year=y, eumetsat=True)
                train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE)
                model.train()
                for i, (satellite_img_features, pv_current, pv_next) in tqdm(enumerate(train_dataloader)):
                    optimiser.zero_grad()
                    satellite_img_features = satellite_img_features.to(device=device, dtype=torch.float32)
                    pv_current = pv_current.to(device=device, dtype=torch.float32)
                    pv_next = pv_next.to(device=device, dtype=torch.float32)
                    predictions = model(
                        satellite_img_features.to(device), pv_current.to(device)
                    )
                    loss = criterion(predictions, pv_next.to(device))
                    if torch.isnan(loss).any():
                        print(f'NaN Error at epoch {epoch} batch {i}')
                        continue
                    else:
                        loss.backward()
                        optimiser.step()
                        train_running_loss += float(loss)
                        train_count += 1
                        if train_count % 100 == 999:
                            print(f"Epoch {epoch + 1}, Train Count {train_count + 1}: {train_running_loss / train_count}")
                            train_performance.append((epoch, train_count, train_running_loss / train_count))
                            # Export a csv of the model performance
                            with open(f'runs/linear_dnn/train_performance.csv', 'w') as f:
                                f.write('epoch,batch,loss\n')
                                for epoch, tc, loss in train_performance:
                                    f.write(f'{epoch},{tc},{loss}\n')
                            if train_count % 2000 == 1999:
                                # Save the model in a folder called runs
                                os.makedirs('runs/linear_dnn', exist_ok=True)
                                torch.save(model.state_dict(), f"runs/linear_dnn/epoch_{epoch + 1}_tc_{train_count + 1}.pt")
            torch.save(model.state_dict(), f"runs/linear_dnn/epoch_{epoch + 1}_tc_{train_count + 1}_final.pt")

        val_months = [1, 4, 7, 10]
        val_loss = 0
        val_count = 0
        model.eval()
        print('Validating')
        for v in val_months:
            val_dataset = IterDataset(month=v, year=2020)
            val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
            for i, (satellite_img_features, pv_current, pv_next) in tqdm(enumerate(val_dataloader)):
                satellite_img_features = satellite_img_features.to(device=device, dtype=torch.float32)
                pv_current = pv_current.to(device=device, dtype=torch.float32)
                pv_next = pv_next.to(device=device, dtype=torch.float32)
                predictions = model(
                    satellite_img_features.to(device), pv_current.to(device)
                )
                loss = criterion(predictions, pv_next.to(device))
                if torch.isnan(loss).any():
                    print(f'NaN Error at epoch {epoch} VC {val_count}')
                    continue
                else:
                    val_loss += float(loss)
                    val_count += 1

        print(f"Validation Loss: {val_loss / val_count}")
        val_performance.append((epoch, val_loss/val_count))
        with open(f'runs/linear_dnn/val_performance.csv', 'w') as f:
            f.write('epoch,loss\n')
            for epoch, loss in val_performance:
                f.write(f'{epoch},{loss}\n')       
        
        print(f'END OF EPOCH {epoch + 1}; Val Loss: {val_loss / val_count}')

if __name__ == "__main__":
    torch.random.manual_seed(0)
    torch.autograd.set_detect_anomaly(True)
    args = {"months": [1, 2, 4, 5, 7, 8, 10, 11], 
            "years": [2020], 
            "dnn_path": None,
            "encoder_path": 'pretrained_encoder/epoch_1_tc_2275_final.pt', 
            "eumetsat": True,
            "weather_variables": ["alb_rad", "clct"],
            }
    main(args)


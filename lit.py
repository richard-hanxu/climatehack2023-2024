import os
from datetime import datetime, time, timedelta
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import xarray as xr
from ocf_blosc2 import Blosc2
from torch.utils.data import DataLoader, IterableDataset
from torchinfo import summary
import json

from dataloader import ChallengeDataset

import pydantic
import lightning.pytorch as pl
import torch

from submission.model import Model, ViTModel, SwinModel, BaseLSTM, MetNet, WeatherModel, CNNWeatherModel#, ViTModelConv
from submission.vits import ViTModelConv
from submission.tcnn import TCNN
from typing import Literal, List, Optional

from torch.optim.lr_scheduler import CyclicLR, LambdaLR, ReduceLROnPlateau, CosineAnnealingLR

import copy
import wandb
import random

class LitModelCfg(pydantic.BaseModel):
    
    ##### MODEL PARAMS ####
    architecture : str = 'vit'
    hidden_dim : int = 6000
    encoder_hidden : int = 768
    mlp_hidden : int = 3000
    n_heads : int = 12
    n_layers : int = 5
    compute_loss : bool = False
    loss : str = 'l1'
    # channels : List[int] = [2, 2, 4, 8]
    # kernels : List[int] = [3, 3, 3, 3]
    out_size : Optional[int] = None
    act : bool = True
    use_transformer : bool = True
    model_diff : bool = False
    image_emb_dim : int = 1

    #### TRAINING PARAMS ####
    lr: float = 4e-4
    wd: float = 0.0
    ema_decay: float = 0.999

    l1_beta : float = 0.5

    ## LR SCHEDULER ##
    scheduler: Literal["linear", "cyclic", "plateau", "cosine"] = 'linear'
    max_lr: float = 1e-3
    max_schedule_step : int = 2000
    scheduler_interval : Literal['step', 'epoch'] = 'step'
    patience : int = 10
    t_max : int = 10

    visualize_n_batches : int = 1
    check_samples_every_n_epochs : int = 10

class EMA(nn.Module):

    def __init__(self, model, beta=0.999):
        super().__init__()

        self.ema_model = copy.deepcopy(model)
        self.ema_model.requires_grad_(False)
        self.ema_model.eval()

        self.beta = beta

    def update(self, model):
        for p, p_ema in zip(model.parameters(), self.ema_model.parameters()):
            p_ema.data.lerp_(p, weight=(1.0 - self.beta))

model_names = {'base': Model,
                'vit': ViTModel, 
                'swin': SwinModel,
                'lstm': BaseLSTM, 
                'metnet': MetNet,
                'vitconv': ViTModelConv,
                'base_weather': WeatherModel,
                'cnn_weather': CNNWeatherModel,
                'tcnn': TCNN}

scheduler = {'linear': lambda cfg, optimizer: LambdaLR(optimizer, lr_lambda=[(lambda step: min(step, cfg.max_schedule_step) / cfg.max_schedule_step)]*2),
             'cyclic': lambda cfg, optimizer: CyclicLR(optimizer, base_lr=cfg.lr, max_lr=cfg.max_lr, step_size_up=cfg.max_schedule_step, cycle_momentum=False),
             'plateau': lambda cfg, optimizer: ReduceLROnPlateau(optimizer, patience=cfg.patience),
             'cosine': lambda cfg, optimizer: CosineAnnealingLR(optimizer, cfg.t_max)}

requires_monitor = {'plateau'}

losses = {'l1': nn.L1Loss(),
          'mse': nn.MSELoss(),
          'smoothl1': nn.SmoothL1Loss(beta=0.3)}


class LitModel(pl.LightningModule):
    
    def __init__(self, config):
        super().__init__()

        self.save_hyperparameters()

        self.full_config = config
        self.config = LitModelCfg.parse_obj(config)
        cfg = self.config
        self.model = model_names[cfg.architecture](**{**dict(cfg), **self.full_config})
        self.scheduler_builder = scheduler[cfg.scheduler]
        self.criterion = losses.get(cfg.loss, nn.L1Loss())
        # self.ema = EMA(self.model, beta=cfg.ema_decay)

    def configure_optimizers(self):
        params = []
        params_no_wd = []

        for name, p in self.model.named_parameters():
            *attrs, name = name.split(".")

            # Get parent module
            parent = self.model
            for k in attrs:
                parent = getattr(parent, k)

            # Sort parameters
            WD_BLACKLIST = (nn.Embedding, nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)
            if isinstance(parent, WD_BLACKLIST) or (name == "bias"):
                params_no_wd.append(p)
            else:
                params.append(p)
        
        cfg = self.config
        optimizer = torch.optim.AdamW(
            params=[{'params': params, 'lr': cfg.lr, 'weight_decay': cfg.wd},
                    {'params': params_no_wd, 'lr': cfg.lr, 'weight_decay': 0.0}],
            # fused=torch.cuda.is_available(),
        )

        scheduler = self.scheduler_builder(cfg, optimizer)
        scheduler_dict = {
                "scheduler": scheduler,
                "interval": cfg.scheduler_interval,
        }
        if cfg.scheduler in requires_monitor:
            scheduler_dict['monitor'] = 'val/loss'
            scheduler_dict['frequency'] = 1
        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler_dict
        }
        
    def _step(self, features, targets, batch_idx, split='train'):
        if self.config.compute_loss:
            loss = self.model(features, targets, self.criterion)
        else:
            predictions = self.model(features)
            loss = self.criterion(predictions, targets)
            if loss < 0.005 and split == 'train' and self.full_config['debug_single']:
                print(predictions[0])
                print(features[0][0])
                print(targets[0])
            # # if split == 'train':
            # if torch.any(torch.isnan(loss)):
            #     self.trainer.save_checkpoint('nan.ckpt')
            #     assert False
        self.log(f"{split}/loss", loss, prog_bar=True, batch_size=self.full_config['batch_size'], on_epoch=True)
        
        if split == 'val':
            if self.config.compute_loss:
                predictions = self.model.predict(features)
            detached_pred, detached_target = predictions.detach(), targets.detach()
            if self.config.loss != 'l1':
                self.log(f'{split}/loss_abs', F.l1_loss(detached_pred, detached_target), prog_bar=True, on_epoch=True, on_step=True)
            if self.full_config['differences']:
                pv = features[0]
                self.log(f'{split}/loss_abs_recon', F.l1_loss(torch.cumsum(detached_pred, 1) + pv[:, [-1]], torch.cumsum(detached_target, 1) + pv[:, [-1]]), on_epoch=True, on_step=True)

        if ((self.current_epoch + 1) % self.config.check_samples_every_n_epochs == 0) and (batch_idx < self.config.visualize_n_batches):
            if self.config.compute_loss:
                predictions = self.model.predict(features)
            detached_pred, detached_target = predictions.detach(), targets.detach()
            self._visualize_results(detached_pred, detached_target, features[0], split, self.full_config['differences'])

        return loss

    def training_step(self, batch, batch_idx):
        *features, targets = batch
        loss = self._step(features, targets, batch_idx, split='train')
        return loss

    def validation_step(self, batch, batch_idx):
        *features, targets = batch
        return self._step(features, targets, batch_idx, split='val')
    
    @torch.no_grad()
    def _visualize_results(self, predictions, targets, pv, split, differences):
        batch_idx = random.randint(0, predictions.shape[0] - 1)
        preds = (torch.cumsum(predictions[batch_idx], 0) + pv[batch_idx][-1]) if differences else predictions[batch_idx]
        targ = (torch.cumsum(targets[batch_idx], 0) + pv[batch_idx][-1]) if differences else targets[batch_idx]
        wandb.log(
            {
                f"pvt_{split}": wandb.plot.line_series(
                    xs = range(60),
                    ys = [torch.cat([pv[batch_idx], preds]), torch.cat([pv[batch_idx], targ])],
                    keys = ["prediction", "target"]),
            }
        )

    # def optimizer_step(self, *args, **kwargs):
    #     super().optimizer_step(*args, **kwargs)
    #     # self.ema.update(self.model)


# device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

# BATCH_SIZE = 32
# EPOCHS = 25

# model = ViTModel().to(device)
# optimizer = optim.Adam(model.parameters(), lr=1e-3)
# training_data = ChallengeDataset('data', features=['pv', 'satellite-hrv'], end_day=25)
# val_data = ChallengeDataset('data', features=['pv', 'satellite-hrv'], start_day=25)
# # test2 = ChallengeDatasetFast('data')

# training_dataloader = DataLoader(training_data, batch_size=BATCH_SIZE, pin_memory=True)
# # training_dataloader2 = DataLoader(test2, batch_size=BATCH_SIZE, pin_memory=True)
# # model, optimizer, training_dataloader = accelerator.prepare(model, optimizer, training_dataloader)

# # from tqdm import tqdm

# # for x in tqdm(training_dataloader):
# #     # print(x)
# #     pass

# criterion = nn.L1Loss()

# total_loss = 0
# total_samples = 0

# for epoch in range(EPOCHS):
#     # print(epoch)
#     for i, (pv, hrv, target) in enumerate(training_dataloader):
#         # print(i)
#         pv, hrv, target = pv.to(device, dtype=torch.float32), hrv.to(device, torch.float32), target.to(device, torch.float32)
#         optimizer.zero_grad()

#         predictions = model(pv, hrv)
#         loss = criterion(predictions, target)
#         loss.backward()
        
#         optimizer.step()
        
#         total_loss += (target.shape[0]) * loss
#         total_samples += target.shape[0]

#         if i % 100 == 0:
#             print(f"{'Iteration ' + str(i) :-^40}")
#             print('Avg. loss: {:.4f}'.format(total_loss / total_samples))
        
import os
from datetime import datetime, time, timedelta
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytz
import random
import subprocess
import torch
import torch.nn as nn
import torch.optim as optim
import xarray as xr
from ocf_blosc2 import Blosc2
from torch.utils.data import IterableDataset
from torchinfo import summary
import json

class IterDataset(IterableDataset):
    def __init__(self, month, year, eumetsat=True, local=False, length=None):
        self.month = month
        self.year = year
        self.eumetsat = eumetsat
        self.site_locations = None
        self.sites = None
        self.local = local
        self.weather_variables = ["alb_rad", "clct"]
        if length is None:
            self.length = 10000
        else:
            self.length = length
        self.timezone_utc = pytz.timezone('UTC')
        self.load_datasets(year, month)

    def load_datasets(self, year, month):
        print(f'Loading datasets for {year}, month {month}')
        if self.local:
            prefix = ''
        if not os.path.exists(f'pv/{year}'):
            os.makedirs(f'pv/{year}')
        if not os.path.exists(f'pv/{year}/{month}.parquet'):
            subprocess.run(['bash', "download_pv.sh", str(year), str(month)])
        print('Loading pv data')
        # self.pv = pd.read_parquet(f"pv/{year}/{month}.parquet").drop("generation_wh", axis=1)
        self.pv = pd.read_parquet(f"s3://richardclimatehack2023/pv/{year}/{month}.parquet", engine="pyarrow").drop("generation_wh", axis=1)
        print('Loading hrv data')
        self.hrv = xr.open_dataset(
            f"zip:///::s3://richardclimatehack2023/satellite-hrv/{year}/satellite-hrv-{month}.zarr.zip",
            engine="zarr",
            chunks="auto",
        )
        print('Loading non-hrv data')
        self.nonhrv = xr.open_dataset(
            f"zip:///::s3://richardclimatehack2023/satellite-nonhrv/{year}/satellite-nonhrv-{month}.zarr.zip",
            engine="zarr",
            chunks="auto",
        )
        print('Loading weather data')
        self.weather = xr.open_dataset(
            f"zip:///::s3://richardclimatehack2023/weather/{year}/weather-{month}.zarr.zip",
            engine="zarr",
            chunks="auto",
        )
        print('Loading site locations')
        if self.site_locations is None:
            with open("indices.json") as f:
                self.site_locations = {
                    data_source: {
                        int(site): (int(location[0]), int(location[1]))
                        for site, location in locations.items()
                    }
                    for data_source, locations in json.load(f).items()
            }
            self.sites = list(self.site_locations["hrv"].keys())
        print('Finished loading')

    def preprocess_weather_variable(self, w, weather_variable):
        if w == "aswdir_s":
            return (weather_variable - 500) / 500.0
        elif w == "aswdifd_s":
            return (weather_variable - 250) / 250.0
        if w == "t_g":
            return (weather_variable - 273) / 100.0
        elif w == "u_10m":
            return (weather_variable - 3.28) / 2.5
        elif w == "v_10m":
            return (weather_variable + 3.28) / 2.5
        else:
            return weather_variable / 100.0

    def round_time(self, dt):
        # Round a datetime object to the nearest hour
        rounded_dt = dt + timedelta(minutes=30)
        _rounded_dt = rounded_dt.replace(minute=0, second=0, microsecond=0)
        return _rounded_dt

    def generate_all_datetimes(self, start_date, end_date, start_time, end_time, interval_minutes):
        current_date = start_date
        all_datetimes = []
    
        while current_date <= end_date:
            current_datetime = datetime.combine(current_date, start_time)
            end_datetime = datetime.combine(current_date, end_time)
    
            while current_datetime <= end_datetime:
                all_datetimes.append(current_datetime)
                current_datetime += timedelta(minutes=interval_minutes)
    
            current_date += timedelta(days=1)
        random.shuffle(all_datetimes)
        return all_datetimes
    
    def _get_image_times(self):
        start_date = datetime(self.year, self.month, 1)
        end_date = datetime(self.year, self.month, 28)
        start_time = datetime.strptime('08:00', '%H:%M').time()
        end_time = datetime.strptime('17:00', '%H:%M').time()
        if self.eumetsat:
            interval_minutes = 5
        else:
            interval_minutes = 60
        all_datetimes = self.generate_all_datetimes(start_date, end_date, start_time, end_time, interval_minutes)
        for dt in all_datetimes[:min(len(all_datetimes), self.length)]:
            try:
                yield dt
            except:
                continue

    def round_time(self, dt):
        # Round a datetime object to the nearest hour
        rounded_dt = dt + timedelta(minutes=30)
        _rounded_dt = rounded_dt.replace(minute=0, second=0, microsecond=0)
        return _rounded_dt

    def __iter__(self):
        for t in self._get_image_times():
            try:
                ind = torch.randint(0, len(self.sites), (1,))
                site = self.sites[ind[0]]
            except:
                print('site error')
                continue
            if self.eumetsat:
                try:
                    # Get PV data for the site over the previous hour
                    pv_features = self.pv.xs(self.timezone_utc.localize(t), drop_level=False)
                    pv_targets = self.pv.xs(self.timezone_utc.localize(t) + timedelta(minutes=5), drop_level=False)
                    site_features = pv_features.xs(site, level=1).to_numpy().squeeze(-1)
                    site_targets = pv_targets.xs(site, level=1).to_numpy().squeeze(-1)
                except Exception as e:
                    print(e)
                    continue
                try:
                    # Get a 128x128 HRV crop centred on the site over the previous hour
                    x, y = self.site_locations["hrv"][site]
                    hrv_features = self.hrv["data"].sel(time=t).to_numpy()[y - 64 : y + 64, x - 64 : x + 64, 0].reshape(1, 128, 128)
                    assert hrv_features.shape == (1, 128, 128)
                    x, y = self.site_locations["nonhrv"][site]
                    nonhrv_features = self.nonhrv["data"].sel(time=t).to_numpy()[y - 64 : y + 64, x - 64 : x + 64, [0, 8, 9]].reshape(3, 128, 128)
                    assert nonhrv_features.shape == (3, 128, 128)
                    data = np.concatenate([hrv_features, nonhrv_features], axis=0)
                    assert data.shape == (4, 128, 128)
                    yield data, site_features, site_targets
                except Exception as e:
                    print(e)
                    continue
            else:
                try:
                    x, y = self.site_locations["weather"][site]
                    combined_weather_features = []
                    closest_hour = self.round_time(t)
                    for w in self.weather_variables:
                        weather_variable = self.weather[w].sel(time=closest_hour, method='nearest').to_numpy()[y - 64 : y + 64, x - 64 : x + 64].reshape(1, 128, 128)
                        weather_variable = self.preprocess_weather_variable(w, weather_variable)
                        combined_weather_features.append(weather_variable)
                    data = np.concatenate([*combined_weather_features], axis=0)
                    assert data.shape == (len(self.weather_variables), 128, 128)
                    yield data
                except Exception as e:
                    raise e

if __name__ == "__main__":
    dataset_1 = IterDataset(month=1, year=2021, eumetsat=True, length=15000)
    for i, (data, feature, target) in enumerate(dataset_1):
        print(i, data.shape, feature.shape, target.shape)
        break
                
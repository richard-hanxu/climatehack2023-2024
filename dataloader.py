from torch.utils.data import DataLoader, IterableDataset, Dataset
from datetime import datetime, time, timedelta

import pandas as pd
import json
site_locations = json.load(open('indices.json')) 
file_reader = {'.parquet': lambda x: pd.read_parquet(x).drop("generation_wh", axis=1), 
                '.parquet1': lambda x: pd.read_parquet(x), 
                '.zip': lambda x: xr.open_dataset(x, engine="zarr", chunks='auto')}

from pathlib import Path

from utils import next_month

from collections import defaultdict
import xarray as xr
from ocf_blosc2 import Blosc2

import random

import lightning.pytorch as pl
import numpy as np

# from optflow_utils import predict_flow
# best = {'pyr_scale': 0.3, 'levels': 1, 'winsize': 4, 'iterations': 8, 'poly_n': 3, 'poly_sigma': 0.7, 'flags': 256, 'n_warmup': 6, 'method':'farneback'}

start_time = time(8)
end_time = time(17)

filter_by_time = {
    'pv': lambda data, time: data.xs(time, drop_level=False), 
    'satellite-hrv': lambda data, time: data["data"].sel(time=time).to_numpy().astype(np.float32),
    'satellite-nonhrv': lambda data, time: data["data"].sel(time=time).to_numpy().astype(np.float32),
    'aerosols': lambda data, time: data['data'].sel(time=time).to_numpy(),
    'weather': lambda data, time: data['__xarray_dataarray_variable__'].sel(time=time).to_numpy()
}

filter_by_site = {
    'pv': lambda data, site: data.xs(int(site), level=1).to_numpy().squeeze(-1).astype(np.float32),
    'satellite-hrv': lambda data, site: data[(slice(None, None),) + tuple(slice(v - 64, v + 64) for v in site_locations['hrv'][site])[::-1]].squeeze(-1),
    'satellite-nonhrv': lambda data, site: data[(slice(None, None),) + tuple(slice(v - 64, v + 64) for v in site_locations['nonhrv'][site])[::-1]],
    'aerosols': lambda data, site: data[(slice(None, None),)*2 + tuple(slice(v - 64, v + 64) for v in site_locations['aerosols'][site])],
    'weather': lambda data, site: data[(slice(None, None),)*2 + tuple(slice(v - 64, v + 64) for v in site_locations['aerosols'][site])],
}

def time_slice(t, ts, td):
    return slice(str(t + ts), str(t + td))

feature_times = {
    'past': (timedelta(0), timedelta(minutes=55)),
    'forecast': (timedelta(hours=0), timedelta(hours=5)),
    'target': (timedelta(hours=1), timedelta(hours=4, minutes=55)),
    'target_diff': (timedelta(minutes=55), timedelta(hours=4, minutes=55))
}

features_ordered = [
    'pv', 'satellite-hrv', 'satellite-nonhrv', 'aerosols', 'weather'
]

feature_types = {
    'pv': 'past',
    'satellite-hrv': 'past',
    'satellite-nonhrv': 'past',
    'aerosols': 'forecast',
    'weather': 'forecast'
}

expected_shapes = {
    'pv': (12,),
    'satellite-hrv': (12, 128, 128),
    'satellite-nonhrv': (12, 128, 128, 11),
    'aerosols': (6, 8, 128, 128),
    'weather': (6, 38, 128, 128)
}

# nonhrv_mean = np.array([0.2512, 0.8506, 0.7393, 0.7793, 0.6255, 0.86  , 0.925 , 0.1864,
#        0.21  , 0.646 , 0.552], dtype=np.float32)
# nonhrv_std = np.array([0.1769 , 0.02827, 0.0528 , 0.02287, 0.1349 , 0.04584, 0.02972,
#        0.1511 , 0.153  , 0.0706 , 0.0802 ], dtype=np.float32)

# feature_norm = {
#     'satellite-hrv': (-0.45043729223385237, 0.8452147761405218),
#     'satellite-nonhrv': (nonhrv_mean[(None,)*3], nonhrv_std[(None,)*3])
# }

time_max = np.array([12, 31, 24])
time_max_shift = np.array([0, 12, 31])

class ChallengeDataset(IterableDataset):
    def __init__(self, data_path, features=None, sites=None, start_day=None, end_day=None, shuffle=False, months=None,
                                    cached_times=None, filter_trivial=False, return_time=False, differences=False):
        self.data_files = defaultdict(dict)
        unique_features = set()
        for x in Path(data_path).rglob('*'):
            if x.is_file() and x.suffix != '.csv' and (features is None or (x.parts[-3] in features)):
                self.data_files[(int(x.parts[-2]), int(x.name.split('.')[0]))][x.parts[-3]] = file_reader[x.suffix](x)
                unique_features.add(x.parts[-3])
        self._sites = sites if sites else list(site_locations["hrv"].keys())
        self.start_day = start_day
        self.end_day = end_day
        self.cached_times = cached_times if cached_times is not None else {month: [x for x in self._get_image_times(month)] for month in self.data_files.keys()}
        self.shuffle = shuffle
        self.features = features if features is not None else list(unique_features)
        self.months = months or list(self.data_files.keys())
        self.return_time = return_time
        self.differences = differences
    def _get_image_times(self, month):
        start_date = datetime(*month, self.start_day or 1)
        end_date = next_month(datetime(*month, 1)) if self.end_day is None else datetime(*month, self.end_day)
        date = start_date
        while date < end_date:
            current_time = datetime.combine(date, start_time)
            while current_time.time() < end_time:
                yield current_time
                current_time += timedelta(minutes=60)
            date += timedelta(days=1)

    def __iter__(self):
        for month in self.months:
            data_slice = self.data_files[month]
            times = self.cached_times[month]
            if self.shuffle:
                random.shuffle(times)
            for time in times:
                time_slices = {k: time_slice(time, *v) for k, v in feature_times.items()}
                features_at_time = {k: filter_by_time[k](v, time_slices[feature_types[k]]) for k, v in data_slice.items()}
                target_at_time = filter_by_time['pv'](data_slice['pv'], time_slices['target' + ('_diff'*self.differences)])
                for site in self._sites:
                    try:
                        features = tuple()
                        for f in self.features:
                            feature_final = filter_by_site[f](features_at_time[f], site)
                            # f_mean, f_std = feature_norm.get(f, (0, 1))
                            # feature_final = (feature_final - f_mean) / f_std
                            # feature_final = feature_final
                            assert feature_final.shape == expected_shapes[f]
                            assert np.isfinite(feature_final).all(), 'nan'
                            features += (feature_final,)
                        target = filter_by_site['pv'](target_at_time, site)#.astype(np.float32)
                        if self.differences:
                            target = target[1:] - target[:-1]
                        # target = target[1:] - target[:-1]
                        assert target.shape == (48,)
                        assert np.isfinite(target).all(), 'nan'
                    except Exception as e:
                        continue

                    if self.return_time:
                        time_n = time + timedelta(hours=1)
                        time_one_hot = np.zeros(time_max.sum(), dtype=np.float32)
                        time_one_hot[np.array([time_n.month, time_n.day, time_n.hour]) + time_max_shift] = 1.
                        features += (time_one_hot,)
                    yield features + (target,)

import copy
import itertools

import torch.distributed as dist

class ChallengeDataModule(pl.LightningDataModule):
    def __init__(self, data_path, num_workers=1, batch_size=32, split_ratio=(0.8, 0.1, 0.1), **data_kwargs):
        super().__init__()
        base_dataset = ChallengeDataset(data_path, **data_kwargs)
        split_indices = {k: [0] + list(itertools.accumulate([int(len(v)*r) for r in split_ratio], lambda x, y: x + y))[:-1] + [len(v)] for k, v in base_dataset.cached_times.items()}
        splits = [dict() for _ in range(3)]
        for k, v in split_indices.items():
            for i, (start, end) in enumerate(zip(v[:-1], v[1:])):
                splits[i][k] = base_dataset.cached_times[k][start:end]
        self.datasets = dict(zip(['train', 'val', 'test'], (ChallengeDataset(data_path, cached_times=split, **data_kwargs) for split in splits)))
        self.num_workers = num_workers
        self.batch_size = batch_size

    def _loader(self, split):
        dataset = self.datasets[split]

        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def train_dataloader(self):
        return self._loader(split="train")

    def val_dataloader(self):
        return self._loader(split="val")

    def test_dataloader(self):
        return self._loader(split="test")


class WeatherDataset(IterableDataset):
    def __init__(self, data_path, sites=None, shuffle=False, cached_times = None, **kwargs):
        self.data_files = defaultdict(dict)
        for x in Path(data_path).rglob('*'):
            if x.is_file() and x.suffix != '.csv' and (x.parts[-3] in ['pv', 'weather']):
                self.data_files[(int(x.parts[-2]), int(x.name.split('.')[0]))][x.parts[-3]] = file_reader[x.suffix](x)
        self._sites = sites if sites else list(site_locations["hrv"].keys())
        self.shuffle = shuffle
        self.cached_times = cached_times if cached_times is not None else {month: [x for x in self._get_image_times(month)] for month in self.data_files.keys()}

    def _get_image_times(self, month):
        start_date = datetime(*month, 1)
        end_date = next_month(datetime(*month, 1))
        date = start_date
        while date < end_date:
            current_time = datetime.combine(date, start_time)
            while current_time.time() < end_time:
                yield current_time
                current_time += timedelta(minutes=60)
            date += timedelta(days=1)

    def __iter__(self):
        for month in self.data_files.keys():
            if self.shuffle:
                random.shuffle(self.cached_times[month])
            data = self.data_files[month]
            for time in self.cached_times[month]:
                try:
                    weather_data = data['weather']['__xarray_dataarray_variable__'].sel(time=time).to_numpy()
                except:
                    continue
                for site in self._sites:
                    try:
                        features = weather_data[(slice(None, None),) + tuple(slice(v - 64, v + 64) for v in site_locations['weather'][site][::-1])]#.isel(**{k: slice(v - 64, v + 64) for k, v in zip(['longitude', 'latitude'], site_locations['weather'][site])})
                        target = data['pv'].loc[str(time), int(site)].to_numpy()[0]
                        assert np.isfinite(target).all(), 'nan'
                        assert np.isfinite(features).all(), 'nan'
                    except Exception as e:
                        continue
                    yield features, target

class WeatherDataModule(pl.LightningDataModule):
    def __init__(self, data_path, num_workers=0, batch_size=32, split_ratio=(0.8, 0.1, 0.1), **data_kwargs):
        super().__init__()
        base_dataset = WeatherDataset(data_path, **data_kwargs)
        split_indices = {k: [0] + list(itertools.accumulate([int(len(v)*r) for r in split_ratio], lambda x, y: x + y))[:-1] + [len(v)] for k, v in base_dataset.cached_times.items()}
        splits = [dict() for _ in range(3)]
        for k, v in split_indices.items():
            for i, (start, end) in enumerate(zip(v[:-1], v[1:])):
                splits[i][k] = base_dataset.cached_times[k][start:end]
        self.datasets = dict(zip(['train', 'val', 'test'], (WeatherDataset(data_path, cached_times=split, **data_kwargs) for split in splits)))
        self.num_workers = num_workers
        self.batch_size = batch_size

    def _loader(self, split):
        dataset = self.datasets[split]
        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def train_dataloader(self):
        return self._loader(split="train")

    def val_dataloader(self):
        return self._loader(split="val")

    def test_dataloader(self):
        return self._loader(split="test")

class ChallengeDatasetSF(IterableDataset):
    def __init__(self, data_path, features=None, sites=None, shuffle=False, months=None,
                                    cached_times=None, filter_trivial=False, differences=False, return_time=False):
        self.data_files = dict()
        unique_features = set()
        for x in Path(data_path).glob('*'):
            if x.suffix != '.txt':
                if (features is None or (x.name.replace('_', '-').split('.')[0] in features)):
                    feature = x.name.replace('_', '-').split('.')[0]
                    self.data_files[feature] = file_reader[x.suffix](x)
                    unique_features.add(feature)
            else:
                if cached_times is None:
                    self.cached_times = [datetime(*xxx) for xxx in set([tuple(int(xx) for xx in l.strip().split()) for l in open(x).readlines()])]
                else:
                    self.cached_times = cached_times

        self._sites = sites if sites else list(site_locations["hrv"].keys())
        self.shuffle = shuffle
        self.features = features if features is not None else list(unique_features)
        self.filter_trivial = filter_trivial
        self.differences = differences
        self.return_time = return_time

    def __iter__(self):
        indices = list(range(len(self.cached_times)))
        if self.shuffle:
            random.shuffle(indices)
        for idx in indices:
            time = self.cached_times[idx]
            time_slices = {k: time_slice(time, *v) for k, v in feature_times.items()}
            features_at_time = {k: filter_by_time[k](v, time_slices[feature_types[k]]) for k, v in self.data_files.items()}
            target_at_time = filter_by_time['pv'](self.data_files['pv'], time_slices['target' + ('_diff'*self.differences)])
            
            for site in self._sites:
                try:
                    target = filter_by_site['pv'](target_at_time, site)#.astype(np.float32)
                    if self.differences:
                        target = target[1:] - target[:-1]
                    assert target.shape == (48,), f'bad shape {target.shape} at time {time} at site {site}'
                    assert np.isfinite(target).all(), 'nan'
                    features = tuple()
                    for f in self.features:
                        feature_final = filter_by_site[f](features_at_time[f], site)
                        # f_mean, f_std = feature_norm.get(f, (0, 1))
                        # feature_final = (feature_final - f_mean) / f_std
                        # feature_final = feature_final
                        assert feature_final.shape == expected_shapes[f], f'bad feature shape for feature {f} expected {expected_shapes[f]} got {feature_final.shape}'
                        assert np.isfinite(feature_final).all(), 'nan'
                        features += (feature_final,)
                    if self.filter_trivial and not self.differences:
                        assert (target.max() > 0.05) or (features[0][-6:].max() > 0.05), 'too small'
                    # target = target[1:] - target[:-1]
                except Exception as e:
                    # print(e)
                    continue
                if self.return_time:
                        time_n = time + timedelta(hours=1)
                        time_one_hot = np.zeros(time_max.sum(), dtype=np.float32)
                        time_one_hot[np.array([time_n.month, time_n.day, time_n.hour]) + time_max_shift] = 1.
                        features += (time_one_hot,)
                yield features + (target,)

class ChallengeDataModuleSF(pl.LightningDataModule):
    def __init__(self, data_path, num_workers=1, batch_size=32, split_ratio=(0.8, 0.1, 0.1), **data_kwargs):
        super().__init__()
        base_dataset = ChallengeDatasetSF(data_path, **data_kwargs)
        times = base_dataset.cached_times
        random.shuffle(times)
        split_indices = [0] + list(itertools.accumulate([int(len(times)*r) for r in split_ratio], lambda x, y: x + y))[:-1] + [len(times)]
        splits = [times[start:end] for start, end in zip(split_indices[:-1], split_indices[1:])]

        self.datasets = dict(zip(['train', 'val', 'test'], (ChallengeDatasetSF(data_path, cached_times=split, **data_kwargs) for split in splits)))
        self.num_workers = num_workers
        self.batch_size = batch_size

    def _loader(self, split):
        dataset = self.datasets[split]

        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def train_dataloader(self):
        return self._loader(split="train")

    def val_dataloader(self):
        return self._loader(split="val")

    def test_dataloader(self):
        return self._loader(split="test")
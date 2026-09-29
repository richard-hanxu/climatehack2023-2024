from s3fs.core import S3FileSystem
from pathlib import Path
from tqdm import tqdm
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument('--features', type=str, nargs='+')
parser.add_argument('--months', type=str, nargs='+')
parser.add_argument('--data_path', type=str, required=False, default='data')
args = parser.parse_args()

total_features = [
    'pv', 'satellite-hrv', 'satellite-nonhrv', 'weather', 'aerosols'
]

endings = {k: ('.parquet' if k == 'pv' else '.zarr.zip') for k in total_features}

data_path = Path(args.data_path)
s3 = S3FileSystem(key='insert key here', secret='insert secret here')

for feature in args.features:
    for month in args.months:
        y, m = month.split(',')
        s3.get(f's3://publicclimatehack/{feature}/{y}/{m}{endings[feature]}', str(data_path / f'{feature}/{y}/{m}{endings[feature]}'), recursive=True)
from datetime import datetime, time, timedelta

def next_month(d):
    return datetime(d.year + d.month // 12, (d.month % 12) + 1, 1)
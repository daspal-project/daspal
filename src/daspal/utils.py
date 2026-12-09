"""
Library including util functions for processing DAS data
"""

import numpy as np
import datetime
from daspal.core import adjust_metadata

from typing import Iterator

#############################################################################
######################## extract time windows ###############################

def gen_time_partitions(
    start: datetime.datetime | np.datetime64,
    end: datetime.datetime | np.datetime64,
    time_window: int | float,
    overlap: float = 0
) -> Iterator[tuple[datetime.datetime | np.datetime64, datetime.datetime | np.datetime64]]:

    """
    Partition a time range into overlapping windows.

    Generates consecutive time windows between `start` and `end`, with an
    optional fractional overlap between adjacent windows. Supports both
    datetime.datetime and np.datetime64 inputs.

    Parameters
    ----------
        start : datetime or np.datetime64
            Start time of the full range.
        end : datetime or np.datetime64
            End time of the full range.
        time_window : int or float
            Duration of each window in seconds.
        overlap : float
            Fraction of `time_window` to overlap between consecutive windows.
            Must be between 0 and 1. Default is 0 (no overlap).

    Yields
    ------
        tuple of (datetime or np.datetime64, datetime or np.datetime64)
            Start and end times of each generated window.
    """

    if not 0 <= overlap < 1:
        raise ValueError("overlap must be between 0 and 1")
    
    # Detect type
    is_np = isinstance(start, np.datetime64)
    
    # Convert time_window to timedelta
    t_win = datetime.timedelta(seconds=time_window) if not is_np else np.timedelta64(int(time_window), 's')
    step  = t_win * (1 - overlap)
    
    start_ = start
    while start_ < end:
        end_ = start_ + t_win  # help solve (END - START) not perfectly divisible by time_window
        if end_ >= end:  # last window
            end_ = end
            yield start_, end_
            break
        yield start_, end_
        start_ += step

#############################################################################

def create_day_windows(
    start: datetime.datetime,
    end: datetime.datetime
) -> Iterator[tuple[datetime.datetime, datetime.datetime]]:

    """
    Generate daily time windows within a defined time range.

    Parameters
    ----------
        start : datetime
            Start time of the full range.
        end : datetime
            End time of the full range.

    Yields
    ------
        tuple of (datetime, datetime)
            Start and end times of each daily window.
    """

    start_ = start
 
    while start_ < end:
        end_ = min(datetime.datetime(start_.year, start_.month, start_.day)
                    +datetime.timedelta(days=1), end)
        yield start_, end_
        start_ = end_

#############################################################################

def correct_dt(xarr, true_dt, start, end):
    """
    Function to correct the data if wrong dt written to file
    created following a bug on optodas processing tree where
    time decimation was not taken into account for the dt
    recording in the metadata

    """

    xarr.attrs['dt'] = true_dt

    t = np.linspace(0, xarr.sizes['time']*xarr.attrs['dt'],
            xarr.sizes['time'], endpoint=False)
    time = xarr.coords['time'][0].values + np.array(t * 1e9, dtype='timedelta64[ns]')
    xarr.coords['time'] = time

    m = adjust_metadata(xarr)
    xarr.attrs = m

    # recut the data
    xarr = xarr.sel(time=(xarr.time >= np.datetime64(start))& (xarr.time < np.datetime64(end)))

    return xarr


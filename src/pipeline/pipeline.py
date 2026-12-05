import numpy as np
import torch
import time
from scipy.stats import gaussian_kde
from scipy.signal import find_peaks

import sys
from pathlib import Path

# Ensure src is on Python path regardless of where code is run from
SRC_ROOT = Path(__file__).resolve().parent.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from helpers.config import *
from helpers.qtransform import *
from model_training.model import *
from MojitoProcessor.io.read import load_processed

import warnings
warnings.filterwarnings('ignore')

FILE_PATH = str(INFERENCE / 'mojito' / 'mojito_processed.h5')
RESULTS_PATH = str(INFERENCE / 'mojito' / 'mojito_results.h5')
WEIGHTS_PATH = str(TRAINING_RESULTS /'run_301126_115929' /'best_model_weights.pth')
DEVICE = torch.device('mps')

RESOLUTION = 128
CHANNELS = 4
WHITE = False

def make_qtransform(tdi_dict, tcen):
    images = np.zeros((RESOLUTION, RESOLUTION, CHANNELS))
    t_axes = np.zeros((RESOLUTION, CHANNELS))
    f_axes = np.zeros((RESOLUTION, CHANNELS))

    j = 0
    for channel in ['A', 'E']:
        for spec in [SPECS['q6'], SPECS['q16']]:
            t_arr, f_arr, data = generate_qscan(tdi_dict, channel, tcen, resolution=RESOLUTION,
                                frange=spec['frange'], trange=spec['trange'], Q=spec['Q'], whiten=WHITE)

            images[:, :, j] = data
            t_axes[:, j] = t_arr
            f_axes[:, j] = f_arr
            j += 1

    return images, t_axes, f_axes

def perform_search(images, t_axes, f_axes, threshold=8, prominence=0.05):
    snrs = np.sqrt(images**2 - 1)
    
    T_opt = []
    for j in range(snrs.shape[-1]):
        snr = snrs[:, :, j]
        t_axis = t_axes[:, j]
        f_axis = f_axes[:, j]
        _, T_grid = np.meshgrid(f_axis, t_axis, indexing="ij")

        T_opt.append(T_grid[snr > threshold])
    
    T_opt = np.concatenate(T_opt)/3600
    try:
        times = np.linspace(np.min(t_axis)/3600, np.max(t_axis)/3600, 250)
        pdf = gaussian_kde(T_opt)(times)
        peaks, _ = find_peaks(pdf, width=1, prominence=prominence)
        events = times[peaks]

    except Exception as e:
        events = []

    return events

def predict(image, model, threshold=0.5):
    image = np.transpose(image, (2,0,1)).astype(np.float32)
    image = torch.from_numpy(image)
    image = image.unsqueeze(0)
    output = model(image.to(DEVICE))
    pred = (torch.sigmoid(output) > threshold).float()[0]
    
    if pred[0] == 1 and pred[1] == 0:
        transient = 1
    elif pred[0] == 0 and pred[1] == 1:
        transient = 2
    elif pred[0] == 1 and pred[1] == 1:
        transient = 12
    else:
        transient = 0

    return transient 

def analyse_segment(segment, model):
    X = segment.data['X']
    Y = segment.data['Y']
    Z = segment.data['Z']
    t = segment.data['t']

    A = (Z-X)/np.sqrt(2)
    E = (X-2*Y+Z)/np.sqrt(6)
    tdi_dict = {'A': A, 'E': E, 't': t}

    tmax = (t[-1]-t[0])/3600
    tcen = 3
    tcens = []
    while tcen+ 3 < tmax:
        tcens.append(tcen)
        tcen += 5
    tcens = np.array(tcens)*3600

    found_times = []
    found_type = []
    found_images = []
    found_taxes = []
    found_faxes = []
    for tcen in tcens:
        images, t_axes, f_axes = make_qtransform(tdi_dict, tcen)
        events = perform_search(images, t_axes, f_axes)
        if len(events) > 0:
            found_times.append(events)
            found_type.append(predict(images, model))
            found_images.append(images)
            found_taxes.append(t_axes)
            found_faxes.append(f_axes)

    if len(found_times) > 0:
        found = {'times': found_times, 
                'images': found_images,
                't_axes': found_taxes,
                'f_axes': found_faxes,
                'types': found_type}
    else:
        found = None

    return found
        
def main():
    model = CNN(width=6, bn=True, normalise=True)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    events = {'times': [], 'images': [],
            't_axes': [], 'f_axes': [], 'types': []}

    loaded_segments, _ = load_processed(FILE_PATH)

    print('Starting transient search and classification...')
    for segment_num in loaded_segments.keys():
        start = time.time()
        segment = loaded_segments[segment_num]
        found = analyse_segment(segment, model)
        if found:
            for key in found:
                events[key].extend(found[key])
        end = time.time()
        print(f'{segment_num} analysis complete in {round((end-start)/60, 2)} mins.')

    if len(events['times']) == 0:
        print('Found nothing.')

    else:
        with h5py.File(RESULTS_PATH, 'w') as h5:
            # Fixed-shape arrays
            h5.create_dataset('images', data=np.stack(events['images']))
            h5.create_dataset('t_axes', data=np.stack(events['t_axes']))
            h5.create_dataset('f_axes', data=np.stack(events['f_axes']))
            h5.create_dataset('types', data=np.array(events['types']))

            # Variable-length arrays
            dt = h5py.vlen_dtype(np.dtype('float64'))
            times_ds = h5.create_dataset('times',
                shape=(len(events['times']),), dtype=dt)

            for i, times in enumerate(events['times']):
                times_ds[i] = times

if __name__ == '__main__':
    main()

    

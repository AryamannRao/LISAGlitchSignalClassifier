# Combine class-specific Q-transform images into a labelled training dataset.
import os
# Limit numerical-library threading so each worker uses one CPU thread.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import numpy as np
import time
import pickle
from pathlib import Path

from scipy.stats import gaussian_kde
from scipy.signal import find_peaks
from scipy.stats import skewnorm
from scipy.optimize import minimize_scalar
from scipy.ndimage import gaussian_filter

# Ensure src is on Python path regardless of where code is run from
SRC_ROOT = Path(__file__).resolve().parent.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from helpers.simulation import *
from helpers.h5file_helpers import *
from helpers.qtransform import *
from helpers.config import *

from itertools import product

RESOLUTION = 128
CHANNELS = 4

OMEGA_RBF_PATH = str(TRAINING_DATASETS / 'samplers' / 'omega_rbf.pkl')
ALPHA_RBF_PATH = str(TRAINING_DATASETS / 'samplers' / 'alpha_rbf.pkl')

IDENTIFIER_DICT = {'000': 0, '100': 1, '001': 2, '101':3,
              '010': 4, '011': 5}

def logfgw(tau, logMc, tau0):
    y = np.zeros(tau.shape)
    y[tau0 > tau] = 0.846 - (5/8)*logMc-(3/8)*np.log10(tau0-tau[tau0 > tau])
    y[tau0 <= tau] = 0
    y[y < -3.5] = 0
    return y

def gaussian2d(x, y, loc, sigma=(5,10)):
    xloc, yloc = loc
    sigma_x, sigma_y = sigma
    gaussian = np.exp(
        -0.5 * (((x - xloc) / sigma_x)**2 +
            ((y - yloc) / sigma_y)**2))
    
    return gaussian/np.max(gaussian)

def get_smbhb_labels(image_metadata, smbhb_data):
    sim_idx = image_metadata['sim_idx']
    t_axes = image_metadata['t_axis']/3600
    f_axes = np.log10(image_metadata['f_axis'])
    
    m1_arr = np.array([smbhb_data[i]['m1'] 
                          for i in range(len(smbhb_data))])[sim_idx]
    m2_arr = np.array([smbhb_data[i]['m2'] 
                              for i in range(len(smbhb_data))])[sim_idx]
    tinj_arr = np.array([smbhb_data[i]['t_inj']/3600 
                                  for i in range(len(smbhb_data))])[sim_idx]
    Mc_arr = np.log10(chirp_mass(m1_arr, m2_arr))

    labels = np.zeros((len(sim_idx), RESOLUTION, RESOLUTION))
    for i in range(len(sim_idx)):
        label = np.zeros((RESOLUTION, RESOLUTION))

        Mc = Mc_arr[i]
        tau0 = tinj_arr[i]
        t_arr = t_axes[i, :, 0]
        f_arr = f_axes[i, :, 0]

        fgw = logfgw(t_arr, Mc, tau0)
        valid = (fgw != 0)
        f_indices = np.abs(f_arr[:, None] - fgw[None, :]).argmin(axis=0)
        t_indices = np.where(valid)[0]
        label[f_indices[valid], t_indices] = 1.0

        label = gaussian_filter(label, sigma=(1.5, 1))
        if label.max() != 0:
            label /= label.max()

        labels[i] = label

    return labels

def get_glitch_labels(image_metadata, glitch_data):
    sim_idx = image_metadata['sim_idx']
    tcens = image_metadata['tcen']
    tstart = 3-tcens/3600
    tend = 9-tcens/3600

    inj_arr = np.array([glitch_data[i]['t_inj']/3600 
                            for i in range(len(glitch_data))])[sim_idx]
    
    inj_loc_arr = ((inj_arr - tstart)/(tend - tstart))*(RESOLUTION - 1)
    floc = ((-2.75 - (-4))/((-1) - (-4)))*(RESOLUTION - 1)
    
    labels = np.zeros((len(tcens), RESOLUTION, RESOLUTION))
    x, y = np.meshgrid(np.arange(RESOLUTION), np.arange(RESOLUTION))
    for i in range(len(tcens)):
        tloc = inj_loc_arr[i]
        labels[i] = gaussian2d(x, y, loc=(tloc, floc))

    return labels

def get_labels(image_metadata, smbhb_data, glitch_data):
    n = len(image_metadata['time_idx'])
    if None in smbhb_data:
        smbhb_label = np.zeros((n, RESOLUTION, RESOLUTION))
    else:
        smbhb_label = get_smbhb_labels(image_metadata, smbhb_data)

    if None in glitch_data:
        glitch_label = np.zeros((n, RESOLUTION, RESOLUTION))
    else:
        glitch_label = get_glitch_labels(image_metadata, glitch_data)

    return np.stack((smbhb_label, glitch_label), axis=-1)

def filter_by_snr(dataset_path, to_find, threshold=8, prominence=0.05):
    with h5py.File(dataset_path, 'r') as f:
        # Load ALL images
        images = f['images'][:]

        # Load ALL image metadata
        t_axes = f['image_metadata/t_axis'][:]
        f_axes = f['image_metadata/f_axis'][:]

    snrs = np.sqrt(images**2 - 1)

    good_idx = []
    for index in range(images.shape[0]):
        T_opt = []
        for j in range(snrs.shape[-1]):
            snr = snrs[index, :, :, j]
            t_axis = t_axes[index, :, j]
            f_axis = f_axes[index, :, j]
            _, T_grid = np.meshgrid(f_axis, t_axis, indexing="ij")

            T_opt.append(T_grid[snr > threshold])
        
        T_opt = np.concatenate(T_opt)/3600
        if len(T_opt) < 2:
            if sum(to_find) == 0:
                good_idx.append(index)
            continue
        try:
            times = np.linspace(np.min(t_axes[index])/3600, np.max(t_axes[index])/3600, 250)
            pdf = gaussian_kde(T_opt)(times)
            peaks, _ = find_peaks(pdf, width=1, prominence=prominence)

            if len(peaks) >= sum(to_find):
                good_idx.append(index)
        except Exception as e:
            print(f"Sample {index}: {e}")

    good_idx = np.array(good_idx)
    return good_idx

def main():
    # Build the merged dataset, then retain only detectable transient examples.
    if os.path.exists(training_dataset_path):
        os.remove(training_dataset_path)
    
    h5file = h5py.File(training_dataset_path, 'w')
    create_imageset(h5file, RESOLUTION, CHANNELS)
    labels_ds = h5file.create_dataset(
                'labels', shape=(0, RESOLUTION, RESOLUTION, 2), maxshape=(None, RESOLUTION, RESOLUTION, 2),
                chunks=(1024, RESOLUTION, RESOLUTION, 2), dtype=np.float32)
    identifier_ds = h5file.create_dataset(
                    'identifier', shape=(0, ), maxshape=(None, ),
                    chunks=(1024,), dtype=np.int32)
    start = time.time()
    for n_smbh, n_insp, n_glitch in product(range(2), repeat=3):
        print(f'Started filtering dataset_{n_smbh}{n_insp}{n_glitch}')

        dataset_path = str(PRIMARY_DATASETS / f'dataset_{n_smbh}{n_insp}{n_glitch}.h5')
        if not os.path.exists(dataset_path):
            continue

        good_idx = filter_by_snr(
            dataset_path,
            to_find=[n_smbh, n_insp, n_glitch],
            threshold=8,
            prominence=0.05
        )

        with h5py.File(dataset_path, 'r') as src:
            images = src['images'][good_idx]
            image_metadata = {key: src[f'image_metadata/{key}'][good_idx]
                for key in ['t_axis', 'f_axis', 'tcen', 'sim_idx', 'time_idx']}
            smbhb_data = [json.loads(x.decode('utf-8'))
                    for x in src['metadata/smbhb_data'][:]]
            glitch_data = [json.loads(x.decode('utf-8'))
                for x in src['metadata/glitch_data'][:]]

            print(f'Making labels for dataset_{n_smbh}{n_insp}{n_glitch}')
            labels = get_labels(image_metadata, smbhb_data, glitch_data)
            identifiers = np.full(len(images), IDENTIFIER_DICT[f'{n_smbh}{n_insp}{n_glitch}'],
                                  dtype=np.int32)

        print(f'Appending images and labels from dataset_{n_smbh}{n_insp}{n_glitch}')
        append_image(h5file, images, image_metadata)
        n_old = labels_ds.shape[0]
        n_new = len(labels)
        labels_ds.resize(n_old + n_new, axis=0)
        labels_ds[n_old:] = labels

        n_old = identifier_ds.shape[0]
        n_new = len(identifiers)
        identifier_ds.resize(n_old + n_new, axis=0)
        identifier_ds[n_old:] = identifiers

    end = time.time()
    print(f'Dataset generated in {round(end - start, 2)} seconds.')

    h5file.close()

if __name__ == "__main__":
    main()

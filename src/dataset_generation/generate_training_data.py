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

def skewed_gaussian(x, mu, alpha, omega):
    z_mode = skewnorm_mode(alpha)
    x_mode = mu + omega * z_mode

    y = skewnorm.pdf(x, alpha, loc=mu, scale=omega)
    y_max = skewnorm.pdf(x_mode, alpha, loc=mu, scale=omega)

    return y / y_max

def skewnorm_mode(alpha):
    result = minimize_scalar(
        lambda z: -skewnorm.pdf(z, alpha),
        bounds=(-10, 10),
        method='bounded')
    return result.x

def gaussian(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma)**2)

def predict_param(dist_val, mass_val, rbf,
                  xlims, ylims):
    xmin, xmax = xlims
    ymin, ymax = ylims
    point = np.array([[
        (dist_val - xmin) / (xmax - xmin),
        (mass_val - ymin) / (ymax - ymin)]])

    return rbf(point)[0]

def get_smbhb_labels(image_metadata, smbhb_data):
    sim_idx = image_metadata['sim_idx']
    tcens = image_metadata['tcen']
    tstart = 3-tcens/3600
    tend = 9-tcens/3600

    inj_arr = np.array([smbhb_data[i]['t_inj']/3600 
                          for i in range(len(smbhb_data))])[sim_idx]
    
    inj_loc_arr = ((inj_arr - tstart)/(tend - tstart))*(RESOLUTION - 1)
    
    m1_arr = np.array([smbhb_data[i]['m1'] 
                          for i in range(len(smbhb_data))])[sim_idx]
    m2_arr = np.array([smbhb_data[i]['m2'] 
                              for i in range(len(smbhb_data))])[sim_idx]
    d_arr = np.array([smbhb_data[i]['d'] 
                                  for i in range(len(smbhb_data))])[sim_idx]
    Mc_arr = np.log10(chirp_mass(m1_arr, m2_arr))
    d_arr = np.log10(d_arr)

    with open(OMEGA_RBF_PATH, 'rb') as f:
        data = pickle.load(f)
        omega_rbf = data['rbf']

    with open(ALPHA_RBF_PATH, 'rb') as f:
        data = pickle.load(f)
        alpha_rbf = data['rbf']
        xmin, xmax = data['xmin'], data['xmax']
        ymin, ymax = data['ymin'], data['ymax']

    labels = np.zeros((len(tcens), RESOLUTION))
    x = np.arange(0, RESOLUTION, 1)
    for i in range(len(tcens)):
        inj = inj_loc_arr[i]
        d = d_arr[i]
        Mc = Mc_arr[i]

        alpha_pred = predict_param(d, Mc, xlims=(xmin, xmax),
                              ylims=(ymin, ymax), rbf=alpha_rbf)
        omega_pred = predict_param(d, Mc, xlims=(xmin, xmax),
                                    ylims=(ymin, ymax), rbf=omega_rbf)
        shift = omega_pred*skewnorm_mode(alpha_pred)

        labels[i] = skewed_gaussian(x, inj-shift, alpha_pred, omega_pred)

    return labels

def get_glitch_labels(image_metadata, glitch_data):
    sim_idx = image_metadata['sim_idx']
    tcens = image_metadata['tcen']
    tstart = 3-tcens/3600
    tend = 9-tcens/3600

    inj_arr = np.array([glitch_data[i]['t_inj']/3600 
                            for i in range(len(glitch_data))])[sim_idx]
    
    inj_loc_arr = ((inj_arr - tstart)/(tend - tstart))*(RESOLUTION - 1)
    
    labels = np.zeros((len(tcens), RESOLUTION))
    x = np.arange(0, RESOLUTION, 1)
    for i in range(len(tcens)):
        inj = inj_loc_arr[i]
        labels[i] = gaussian(x, mu=inj, sigma=8)

    return labels

def get_labels(image_metadata, smbhb_data, glitch_data):
    n = len(image_metadata['time_idx'])
    if None in smbhb_data:
        smbhb_label = np.zeros((n, RESOLUTION))
    else:
        smbhb_label = get_smbhb_labels(image_metadata, smbhb_data)

    if None in glitch_data:
        glitch_label = np.zeros((n, RESOLUTION))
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
                'labels', shape=(0, RESOLUTION, 2), maxshape=(None, RESOLUTION, 2),
                chunks=(1024, RESOLUTION, 2), dtype=np.float32)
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
            threshold=5,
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

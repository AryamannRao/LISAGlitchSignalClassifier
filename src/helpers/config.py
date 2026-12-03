# Centralise project paths and shared simulation/model configuration.
from pathlib import Path
import numpy as np
import h5py

# Derive all paths from the repository root rather than the working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

SRC = PROJECT_ROOT / 'src'
DIST = PROJECT_ROOT / 'dist'
TRAINING_DATASETS = DIST / 'training_datasets'
TRAINING_RESULTS = DIST / 'training_results'
INFERENCE = DIST / 'inference'
PSD_PATH = DIST / 'psd_estimates'
FIGURES = DIST / 'figures'
LPF_DATASETS = INFERENCE / 'lpf_datasets'

TESTING_DATASETS = TRAINING_DATASETS / 'testing'
PRIMARY_DATASETS = TRAINING_DATASETS / 'primary'

# Standard input/output file paths used by the generation and inference scripts.
orbits_path = str(DIST/ 'orbits' / 'orbits.h5')
simulation_path = str(DIST / 'default_simulation_output.h5')
glitch_path = str(DIST / 'default_glitch_output.h5')
smbhb_path = str(DIST / 'default_smbhb_output.h5')

lpf_library_path = str(LPF_DATASETS / 'lpf-glitch-library.h5')
lpf_ord_param_path = str(LPF_DATASETS / 'glitch_params_ordinary.txt')
lpf_cold_param_path = str(LPF_DATASETS / 'glitch_params_cold.txt')

# Training and test dataset destinations for each signal class.
training_dataset_path = str(TRAINING_DATASETS / 'training_dataset.h5')

# Random-forest filters used to select viable injection parameters.
glitch_forest_path = str(TRAINING_DATASETS / 'glitch_random_forest.joblib')
smbhb_forest_path = str(TRAINING_DATASETS / 'smbhb_random_forest.joblib')

# Paths for transient time-centering inference inputs and results.
glitch_timecen_path = str(INFERENCE / 'time_centering' / 'glitch_timecen.h5')
smbhb_timecen_path = str(INFERENCE / 'time_centering' / 'smbhb_timecen.h5')
timecen_result_path = str(INFERENCE / 'time_centering' / 'inference_results.npz')

with h5py.File(orbits_path, 'r') as orb:
    # Use the midpoint of the available orbit ephemeris as the default start time.
    orb_t0 = orb.attrs['t0']
    orb_size = orb.attrs['size']
    orb_dt = orb.attrs['dt']

# Shared simulation, Q-transform, and neural-network settings.
PIPE = {'t0': orb_t0 + orb_size*orb_dt/2, 'dt': 1,'size': int(12 * 3600 / 1),
        'keep_noises': ['test-mass', 'oms']}
SPECS = {'q16': {'trange':(-3, 3), 'frange':(1e-4, 1e-1), 'Q':16},
         'q6': {'trange':(-3, 3), 'frange':(1e-4, 1e-1), 'Q':6}}
MODEL_PARAMS = {'width': 6, 'bn': True, 'normalise': True, 'target_size': 2,
                'drop': 0.0, 'num_epochs': 5, 'learning_rate': 0.001,
                'batch_size': 64, 'plot_every': 33}

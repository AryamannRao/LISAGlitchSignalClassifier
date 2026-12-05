# Build Q-transform time-frequency representations for TDI signals.
import numpy as np
from scipy.interpolate import interp1d, RectBivariateSpline
from scipy.signal.windows import tukey
from gwpy.timeseries import TimeSeries
from helpers.config import *

def whiten_with_psd(signal, channel, dt):
    psd_data = np.load(PSD_PATH / f'psd_{channel}.npz')
    f_psd = psd_data['f_psd']
    psd = psd_data['psd']

    window = tukey(len(signal), alpha=0.1)
    signal = signal*window

    # Fourier transform of the signal
    freq = np.fft.rfftfreq(len(signal), d=dt)
    signal_f = np.fft.rfft(signal) * dt

    # Interpolate PSD onto the signal's frequency grid
    psd_interp = interp1d(
        f_psd, psd,
        bounds_error=False,
        fill_value=np.nan)(freq)

    # Whiten in the frequency domain
    white_f = signal_f / np.sqrt(psd_interp)

    # Convert back to the time domain
    white_signal = np.fft.irfft(white_f / dt, n=len(signal))

    return white_signal

def generate_ft_arr(frange, trange, Q):
    # Create Q-dependent frequency bins and their corresponding time samples.
    fmin, fmax = frange
    tmin, tmax = trange
    
    f=fmin
    f_arr = [fmin]
    while f <= fmax:
        f = f + (f/Q)*(2*np.sqrt(2))
        f_arr.append(f)
    
    t_arr = []
    for f in f_arr:
        t = tmin
        tslice = [tmin]
        while t <= tmax:
            t = t + (Q/f)*(1/(np.sqrt(2)*np.pi))
            tslice.append(t)
        t_arr.append(tslice)

    return f_arr, t_arr

def q_transform(times, signal, Q, frange, trange, resolution):
    # Compute a normalized constant-Q transform and resample it to a square grid.
    f_arr, t_arr = generate_ft_arr(frange, trange, Q)

    QT = []
    for i, f in enumerate(f_arr):
        t_slice = t_arr[i]
        out_slice = []
        for t in t_slice:
            # Set the Gaussian window duration for this frequency and Q value.
            tau = Q/(np.sqrt(2)*np.pi*f)
            
            seg = np.where((times > t - 4*tau) & (times < t + 4*tau))[0]
            timeseg = times[seg]
            sigseg = signal[seg]
            sigseg = sigseg*np.hanning(len(sigseg))
            
            window = np.exp(-0.5 * ((timeseg-t)/tau)**2) * np.exp(-2j*np.pi*f*(timeseg-t))
            window /= np.sqrt(np.sum(np.abs(window)**2))
            out_slice.append(np.abs(np.sum(sigseg * window)))
        try:
            f = interp1d(t_slice, out_slice, kind='cubic', fill_value='extrapolate')
        except:
            f = interp1d(t_slice, out_slice, kind='linear', fill_value='extrapolate')
        QT.append(f(t_arr[-1]))

    QT = np.array(QT)
    # Normalize each frequency row by its median power.
    QT /= np.median(QT, axis=1, keepdims=True)
    
    f_new = np.logspace(np.log10(np.min(f_arr)), np.log10(np.max(f_arr)), resolution, endpoint=True)
    t_new = np.linspace(np.min(t_arr[-1]), np.max(t_arr[-1]), resolution, endpoint=True)
    
    # Interpolate irregular constant-Q samples onto a common image grid.
    cubicspline = RectBivariateSpline(f_arr, t_arr[-1], QT, kx=3, ky=3)
    QTnew = cubicspline(f_new, t_new)
    QTnew = np.clip(QTnew, 1e-12, None)
    
    return t_new, f_new, QTnew

def generate_qscan(tdi_dict, channel, tcen, 
                   frange, trange, Q, resolution, whiten=True):
    # Crop a TDI channel around an event and return its Q-transform image.
    t = tdi_dict['t']
    dt = t[1]-t[0]
    signal = TimeSeries(tdi_dict[channel], dt=dt, t0=t[0])
    if whiten:
        signal = whiten_with_psd(signal, channel, dt=dt)
    
    time_secs = signal.times.value
    time_hrs = time_secs/3600
    
    # Select the time window requested around the event location.
    tcen = t[0] + tcen
    index = np.where((time_hrs <= tcen/3600 + trange[1]) & (time_hrs >= tcen/3600 + trange[0]))[0]
    sigslice = signal[index].value
    timeslice = signal[index].times.value
    
    t_arr, f_arr, QT = q_transform(timeslice, sigslice, Q=Q, resolution=resolution,
                        frange=frange, trange=(np.min(timeslice),np.max(timeslice)))

    return t_arr, f_arr, QT

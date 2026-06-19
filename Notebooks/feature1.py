import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.spatial import ConvexHull
from scipy.signal import butter, filtfilt, welch, find_peaks, lfilter
from scipy.integrate import trapezoid




#path lenght
def compute_magnitude(df, x_col="Acc_X", y_col="Acc_Y"):
    """
    Compute the resultant acceleration magnitude at each time step.
    magnitude = sqrt(x² + y²)
    """
    mag = np.sqrt(df[x_col]**2 + df[y_col]**2 )
    return mag


def path_length(df, x_col="Acc_X", y_col="Acc_Y"):
    """
    Total path length of the acceleration signal.
    Sum of Euclidean distances between consecutive magnitude samples.
    path_length = Σ |mag[i+1] - mag[i]|
    """
    mag = compute_magnitude(df, x_col, y_col)
    return float(np.sum(np.abs(np.diff(mag.values))))


# sway area

def sway_area(df, x_col="Acc_X", y_col="Acc_Y"):
    """
    Approximate sway area using a 95% confidence ellipse on the AP/ML plane.
    Area = π * a * b
    where a and b are the semi-axes of the ellipse derived from the
    covariance matrix of (Acc_X, Acc_Y).
    """
    x = df[x_col].values
    y = df[y_col].values
 
    cov = np.cov(x, y)
    eigenvalues = np.linalg.eigvalsh(cov)
 
    # 95% confidence scaling factor (chi-squared, df=2)
    scale = 2.4477  # sqrt(5.991)
 
    # semi-axes
    a = scale * np.sqrt(np.maximum(eigenvalues[1], 0))
    b = scale * np.sqrt(np.maximum(eigenvalues[0], 0))
 
    area = np.pi * a * b
    return float(area)



#rms 

def rms(df, x_col, y_col):
    """
    Root Mean Square of the acceleration magnitude.
    RMS = sqrt(mean(magnitude²))
    Reflects overall intensity of postural sway.
    """
    mag = compute_magnitude(df, x_col, y_col)
    return float(np.sqrt(np.mean(mag.values**2)))


#freq features
 
def spectral_features(df, x_col, y_col, fs=100.0):
    magnitude = np.sqrt(df[x_col]**2 + df[y_col]**2).values
    magnitude_centered = magnitude - np.mean(magnitude)
    
    N = len(magnitude_centered)
    f, Pxx = welch(magnitude_centered, fs=fs, nperseg=N)
    
    # THRESH between 0.15 and 10
    freq_mask = (f >= 0.15) & (f <= 10.0)
    f_masked = f[freq_mask]
    Pxx_masked = Pxx[freq_mask]
    
    peak_freq = float(f_masked[np.argmax(Pxx_masked)])
    total_power = float(trapezoid(Pxx_masked, f_masked))
    mean_power_freq = float(np.sum(f_masked * Pxx_masked) / np.sum(Pxx_masked)) if np.sum(Pxx_masked) > 0 else 0.0

    return {
        "peak_freq": peak_freq,
        "mean_power_freq": mean_power_freq,
        "total_power": total_power,
    }


#sample entropy
from nolds import sampen

def sample_entropy_feature(df, x_col, y_col):
    magnitude = np.sqrt(df[x_col]**2 + df[y_col]**2).values
    magnitude_centered = magnitude - np.mean(magnitude)
    
    se = sampen(magnitude_centered)
    return se




#features

def extract_all_features(
    df,
    x_col,
    y_col,
    fs=100.0,
    sampEn_m=2,
    sampEn_r=0.2,
    patient_id=None,
):
    """
    Extract all balance features from a single signal DataFrame.
 
    Parameters
    ----------
    df         : DataFrame with columns Acc_X, Acc_Y, Acc_Z and Time index
    fs         : sampling frequency in Hz
    patient_id : optional label added to result dict
 
    Returns
    -------
    dict with all features
    """
    spectral = spectral_features(df, x_col, y_col, fs=fs)
 
    features = {
        "patient_id"      : patient_id,
        "n_samples"       : len(df),
        "duration_s"      : float(df.index.max() - df.index.min()),
        # --- sway features ---
        "path_length"     : path_length(df, x_col, y_col),
        "sway_area"       : sway_area(df, x_col, y_col),
        "rms"             : rms(df, x_col, y_col),
        # --- spectral features ---
        "peak_freq"       : spectral["peak_freq"],
        "mean_power_freq" : spectral["mean_power_freq"],
        "total_power"     : spectral["total_power"],
        # --- complexity ---
        "sample_entropy"  : sample_entropy_feature(df, x_col, y_col),
    }
 
    return features


def extract_features_batch(signal_list,x_col, y_col, filenames=None, fs=100.0):
    """
    Extract features from a list of signal DataFrames (output of preprocess_event_IMU).
 
    Parameters
    ----------
    signal_list : list of DataFrames
    filenames   : optional list of patient/file names (same length as signal_list)
    fs          : sampling frequency in Hz
 
    Returns
    -------
    pd.DataFrame with one row per patient and one column per feature
    """
    results = []
    for i, df in enumerate(signal_list):
        pid = filenames[i] if filenames is not None else f"patient_{i:03d}"
        try:
            feat = extract_all_features(df,x_col=x_col, y_col=y_col ,patient_id=pid, fs=fs)
        except Exception as e:
            print(f"  Error extracting features for {pid}: {e}")
            feat = {"patient_id": pid}
        results.append(feat)
 
    return pd.DataFrame(results).set_index("patient_id")
import wfdb
import numpy as np
from scipy.signal import butter, filtfilt

# -------------------------------
# STEP 1: DOWNLOAD DATASET
# -------------------------------

print("Downloading MIT-BIH dataset...")
wfdb.dl_database('mitdb', dl_dir='mit_bih')

# -------------------------------
# STEP 2: FILTER FUNCTION
# -------------------------------

def bandpass_filter(signal, fs=360):
    low = 0.5 / (0.5 * fs)
    high = 40 / (0.5 * fs)
    b, a = butter(4, [low, high], btype='band')
    return filtfilt(b, a, signal)

def normalize(signal):
    return (signal - np.mean(signal)) / np.std(signal)

# -------------------------------
# STEP 3: WINDOWING
# -------------------------------

def create_windows(signal, window_size=1800):
    windows = []
    for i in range(0, len(signal) - window_size, window_size):
        windows.append(signal[i:i+window_size])
    return np.array(windows)

# -------------------------------
# STEP 4: LABELING
# -------------------------------

def label_windows(ann_samples, ann_symbols, signal_length, window_size=1800):
    labels = []
    
    for start in range(0, signal_length - window_size, window_size):
        end = start + window_size
        
        beats = [
            ann_symbols[i]
            for i, s in enumerate(ann_samples)
            if start <= s < end
        ]
        
        if len(beats) == 0:
            labels.append(0)
        elif all(b == 'N' for b in beats):
            labels.append(0)
        else:
            labels.append(1)
    
    return np.array(labels)

# -------------------------------
# STEP 5: PROCESS MULTIPLE RECORDS
# -------------------------------

X_all = []
Y_all = []

records = ['100', '101', '102', '103', '104']  # you can add more later

for rec in records:
    print(f"Processing record {rec}...")
    
    record = wfdb.rdrecord(f'mit_bih/{rec}')
    annotation = wfdb.rdann(f'mit_bih/{rec}', 'atr')
    
    signal = record.p_signal[:, 0]
    
    # preprocessing
    signal = bandpass_filter(signal)
    signal = normalize(signal)
    
    windows = create_windows(signal)
    labels = label_windows(annotation.sample, annotation.symbol, len(signal))
    
    min_len = min(len(windows), len(labels))
    
    X_all.extend(windows[:min_len])
    Y_all.extend(labels[:min_len])

# -------------------------------
# STEP 6: SAVE DATA
# -------------------------------

X = np.array(X_all)
Y = np.array(Y_all)

print("Final dataset shape:", X.shape, Y.shape)

np.save("X.npy", X)
np.save("Y.npy", Y)

print("Dataset saved as X.npy and Y.npy")
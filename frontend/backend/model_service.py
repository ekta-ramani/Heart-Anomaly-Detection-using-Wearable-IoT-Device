"""Model inference service for ECG anomaly detection."""
import numpy as np
import os
import json
from pathlib import Path
from tensorflow.keras.models import load_model
import tensorflow as tf
import logging

logger = logging.getLogger(__name__)


class ModelService:
    """Service for loading and running ECG models."""
    
    # Use main transformer model backend with corrected threshold
    TRAINED_DEFAULT_THRESHOLD = 0.5
    TRAINED_DEFAULT_MODEL = "main/ecg_transformer_model_final.h5"

    def __init__(self, models_dir):
        """Initialize model service.
        
        Args:
            models_dir: Directory containing trained models
        """
        self.models_dir = models_dir
        self.models = {}
        self.current_model = None
        self.threshold = self.TRAINED_DEFAULT_THRESHOLD
        
    def load_model(self, model_name):
        """Load a model from disk.
        
        Args:
            model_name: Name of model file (e.g., 'ecg_transformer_model.h5')
            
        Returns:
            Loaded model or None if failed
        """
        if model_name in self.models:
            return self.models[model_name]

        model_path = model_name
        if not os.path.isabs(model_path):
            model_path = os.path.join(self.models_dir, model_name)
        model_path = os.path.normpath(model_path)
        
        if not os.path.exists(model_path):
            logger.error(f"Model not found: {model_path}")
            return None
            
        try:
            lower = str(model_path).lower()
            if lower.endswith('.tflite'):
                interpreter = tf.lite.Interpreter(model_path=model_path)
                interpreter.allocate_tensors()
                model = {
                    'type': 'tflite',
                    'interpreter': interpreter,
                    'input_details': interpreter.get_input_details()[0],
                    'output_details': interpreter.get_output_details()[0],
                }
            else:
                model = load_model(model_path)
            cache_key = model_name if not os.path.isabs(model_name) else os.path.relpath(model_path, self.models_dir)
            self.models[cache_key] = model
            logger.info(f"Loaded model: {cache_key}")
            return model
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {str(e)}")
            return None
    
    def set_current_model(self, model_name, threshold=TRAINED_DEFAULT_THRESHOLD):
        """Set the current model to use for inference.
        
        Args:
            model_name: Name of model to use
            threshold: Decision threshold (0-1)
            
        Returns:
            True if successful, False otherwise
        """
        model = self.load_model(model_name)
        if model is None:
            return False
            
        self.current_model = model
        self.current_model_name = model_name
        self.threshold = float(threshold)
        return True
    
    def get_available_models(self):
        """Get list of available models in models directory.
        
        Returns:
            List of model filenames
        """
        if not os.path.exists(self.models_dir):
            return []

        models = []
        for root, _dirs, files in os.walk(self.models_dir):
            for filename in files:
                if filename.lower().endswith('.h5'):
                    full_path = os.path.join(root, filename)
                    rel_path = os.path.relpath(full_path, self.models_dir)
                    models.append(rel_path)

        return sorted(models)

    def _target_timesteps(self):
        """Infer required input timesteps from the active model shape."""
        if self.current_model is None:
            return None
        try:
            shape = getattr(self.current_model, 'input_shape', None)
            if isinstance(shape, list) and shape:
                shape = shape[0]
            if not shape or len(shape) < 2:
                return None
            steps = shape[1]
            if steps is None:
                return None
            return int(steps)
        except Exception:
            return None

    def _target_timesteps_for_model(self, model):
        """Infer required timesteps for a specific model instance."""
        if model is None:
            return None
        try:
            if isinstance(model, dict) and model.get('type') == 'tflite':
                shape = model['input_details'].get('shape', None)
                if shape is None or len(shape) < 2:
                    return None
                steps = shape[1]
                if steps is None:
                    return None
                return int(steps)

            shape = getattr(model, 'input_shape', None)
            if isinstance(shape, list) and shape:
                shape = shape[0]
            if not shape or len(shape) < 2:
                return None
            steps = shape[1]
            if steps is None:
                return None
            return int(steps)
        except Exception:
            return None

    def _normalize_window_length(self, ecg_1d, target_len=None):
        """Normalize 1D ECG window to model-required length via crop/pad/resample."""
        arr = np.asarray(ecg_1d, dtype=np.float32).flatten()
        if arr.size == 0:
            raise ValueError("ECG data is empty")

        if target_len is None:
            target_len = self._target_timesteps()
        if target_len is None or target_len <= 0:
            return arr

        if arr.size == target_len:
            return arr

        # Mild length mismatch: center crop or zero-pad to preserve waveform shape.
        mismatch_ratio = abs(arr.size - target_len) / float(target_len)
        if mismatch_ratio <= 0.20:
            if arr.size > target_len:
                start = (arr.size - target_len) // 2
                return arr[start:start + target_len]
            out = np.zeros((target_len,), dtype=np.float32)
            left = (target_len - arr.size) // 2
            out[left:left + arr.size] = arr
            return out

        # Larger mismatch: linear resample to avoid losing too much signal content.
        src_x = np.linspace(0.0, 1.0, num=arr.size, dtype=np.float32)
        dst_x = np.linspace(0.0, 1.0, num=target_len, dtype=np.float32)
        return np.interp(dst_x, src_x, arr).astype(np.float32)

    def _prepare_ecg_batch(self, ecg_data, target_len=None):
        """Prepare ECG input as normalized (1, timesteps, 1) float32 batch."""
        if isinstance(ecg_data, list):
            ecg_data = np.array(ecg_data, dtype=np.float32)
        else:
            ecg_data = np.asarray(ecg_data, dtype=np.float32)

        if ecg_data.ndim == 3:
            ecg_data = ecg_data[0]
        if ecg_data.ndim == 2:
            if ecg_data.shape[1] == 1:
                ecg_data = ecg_data[:, 0]
            else:
                ecg_data = ecg_data.reshape(-1)
        if ecg_data.ndim != 1:
            raise ValueError(f"Unsupported ECG input shape: {ecg_data.shape}")

        ecg_data = self._normalize_window_length(ecg_data, target_len=target_len)
        ecg_data = ecg_data.reshape(1, -1, 1)

        mean = np.mean(ecg_data)
        std = np.std(ecg_data)
        if std > 0:
            ecg_data = (ecg_data - mean) / std

        return ecg_data
    
    def predict(self, ecg_data):
        """Predict anomaly for ECG data.
        
        Args:
            ecg_data: Array of ECG values, shape (samples,) or (1, samples, 1)
            
        Returns:
            Dictionary with prediction results:
                {
                    'anomaly': bool,
                    'confidence': float (0-1),
                    'model': str,
                    'threshold': float
                }
        """
        if self.current_model is None:
            raise ValueError("No model set for inference")
        
        try:
            ecg_data = self._prepare_ecg_batch(ecg_data, target_len=self._target_timesteps())
            
            # Run prediction
            predictions = self.current_model.predict(ecg_data, verbose=0)
            
            # Handle different output formats
            if isinstance(predictions, list):
                confidence = float(predictions[0][0])
            else:
                confidence = float(predictions[0][0])
            
            # Apply threshold
            anomaly = confidence >= self.threshold
            
            return {
                'anomaly': bool(anomaly),
                'confidence': float(confidence),
                'model': self.current_model_name,
                'threshold': self.threshold
            }
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            raise

    def predict_with_model(self, ecg_data, model_name, threshold):
        """Run one-off inference using a specific model and threshold.

        This does not mutate the globally selected backend model.
        """
        model = self.load_model(model_name)
        if model is None:
            raise ValueError(f"Requested model not available: {model_name}")

        target_len = self._target_timesteps_for_model(model)
        batch = self._prepare_ecg_batch(ecg_data, target_len=target_len)
        if isinstance(model, dict) and model.get('type') == 'tflite':
            inp = model['input_details']
            out = model['output_details']
            tensor = batch.astype(np.float32)

            in_scale, in_zero = inp.get('quantization', (0.0, 0))
            if inp['dtype'] in (np.int8, np.uint8) and in_scale not in (0.0, None):
                tensor = np.round(tensor / float(in_scale) + float(in_zero))
                if inp['dtype'] == np.int8:
                    tensor = np.clip(tensor, -128, 127)
                else:
                    tensor = np.clip(tensor, 0, 255)
                tensor = tensor.astype(inp['dtype'])
            else:
                tensor = tensor.astype(inp['dtype'])

            interpreter = model['interpreter']
            interpreter.set_tensor(inp['index'], tensor)
            interpreter.invoke()
            pred = interpreter.get_tensor(out['index'])
            out_val = pred.astype(np.float32).flatten()[0]
            out_scale, out_zero = out.get('quantization', (0.0, 0))
            if out['dtype'] in (np.int8, np.uint8) and out_scale not in (0.0, None):
                out_val = (out_val - float(out_zero)) * float(out_scale)
            confidence = float(out_val)
        else:
            predictions = model.predict(batch, verbose=0)
            confidence = float(predictions[0][0])

        confidence = float(max(0.0, min(1.0, confidence)))
        thr = float(threshold)
        return {
            'anomaly': bool(confidence >= thr),
            'confidence': float(confidence),
            'model': model_name,
            'threshold': thr,
        }
    
    def batch_predict(self, ecg_readings):
        """Predict anomalies for multiple ECG readings.
        
        Args:
            ecg_readings: List of ECG data arrays
            
        Returns:
            List of prediction results
        """
        results = []
        for reading in ecg_readings:
            try:
                result = self.predict(reading)
                results.append(result)
            except Exception as e:
                logger.error(f"Batch prediction error: {str(e)}")
                results.append({'error': str(e)})
        
        return results
    
    def estimate_heart_rate(self, ecg_data, sampling_rate=250):
        """Estimate heart rate from ECG data.
        
        Args:
            ecg_data: Array of ECG values
            sampling_rate: Sampling rate in Hz (default 250)
            
        Returns:
            Estimated BPM or None if estimation failed
        """
        try:
            ecg_data = np.array(ecg_data, dtype=np.float32)
            if ecg_data.size < max(250, int(2 * sampling_rate)):
                return None
            
            # Band-pass filter for QRS-focused range (~5-20 Hz)
            from scipy import signal
            nyquist = sampling_rate / 2.0
            low = max(0.5, 5.0 / nyquist)
            high = min(0.99, 20.0 / nyquist)
            if not (0 < low < high < 1):
                return None
            b, a = signal.butter(3, [low, high], btype='band')
            filtered = signal.filtfilt(b, a, ecg_data)
            
            # Use absolute signal envelope and adaptive thresholds
            envelope = np.abs(filtered)
            min_distance = max(1, int(sampling_rate * (60.0 / 180.0)))
            prominence = max(0.05, float(np.std(envelope) * 0.35))
            height = float(np.percentile(envelope, 60))
            peaks, _ = signal.find_peaks(
                envelope,
                distance=min_distance,
                prominence=prominence,
                height=height
            )
            
            if len(peaks) < 2:
                return None
            
            # Calculate HR from RR intervals with outlier trimming
            intervals = np.diff(peaks).astype(np.float32)
            rr_seconds = intervals / float(sampling_rate)
            rr_seconds = rr_seconds[(rr_seconds >= 0.33) & (rr_seconds <= 1.5)]
            if rr_seconds.size < 2:
                return None

            mean_rr = float(np.median(rr_seconds))
            if mean_rr <= 0:
                return None
            
            # Convert to BPM
            bpm = 60.0 / mean_rr

            # Harmonic correction for over/under-detected peaks.
            while bpm > 180.0:
                bpm /= 2.0
            while bpm < 40.0:
                bpm *= 2.0

            if 40.0 <= bpm <= 180.0:
                return float(bpm)

            # Fallback: dominant frequency in physiologic band.
            detrended = signal.detrend(ecg_data)
            freqs, power = signal.welch(
                detrended,
                fs=float(sampling_rate),
                nperseg=min(1024, detrended.size)
            )
            band = (freqs >= 0.67) & (freqs <= 3.0)
            if not np.any(band):
                return None
            band_freqs = freqs[band]
            band_power = power[band]
            if band_power.size == 0:
                return None
            dominant_hz = float(band_freqs[int(np.argmax(band_power))])
            bpm = dominant_hz * 60.0
            if bpm < 40.0 or bpm > 180.0:
                return None
            
            return float(bpm)
        except Exception as e:
            logger.error(f"Heart rate estimation failed: {str(e)}")
            return None

    def estimate_ppg_heart_rate(self, ppg_data, sampling_rate=125):
        """Estimate heart rate from PPG using a BIDMC-inspired robust pipeline."""
        try:
            signal_data = np.array(ppg_data, dtype=np.float32).flatten()
            if signal_data.size < max(int(2 * sampling_rate), 150):
                return None

            from scipy import signal

            fs = float(max(1, sampling_rate))
            detrended = signal.detrend(signal_data)

            # BIDMC-style physiologic pulse band (approx 40-180 BPM => 0.67-3.0 Hz).
            lo_hz, hi_hz = 0.67, 3.0
            nyq = 0.5 * fs
            low = max(1e-4, lo_hz / nyq)
            high = min(0.999, hi_hz / nyq)
            if high <= low:
                filtered = detrended
            else:
                b, a = signal.butter(3, [low, high], btype='band')
                filtered = signal.filtfilt(b, a, detrended)

            kernel = max(5, int(0.10 * fs) | 1)
            smooth = signal.savgol_filter(filtered, kernel, 2, mode='interp')

            min_distance = max(1, int(0.33 * fs))
            prominence = max(1e-5, float(np.std(smooth) * 0.30))
            height = float(np.percentile(smooth, 70))
            peaks, _ = signal.find_peaks(
                smooth,
                distance=min_distance,
                prominence=prominence,
                height=height,
            )

            if peaks.size >= 2:
                rr = np.diff(peaks).astype(np.float32) / fs
                rr = rr[(rr >= 0.33) & (rr <= 1.5)]
                if rr.size >= 2:
                    bpm = 60.0 / float(np.median(rr))
                    if 40.0 <= bpm <= 180.0:
                        return float(bpm)

            # Autocorrelation fallback is robust for periodic but low-amplitude windows.
            centered = smooth - np.mean(smooth)
            acf = signal.correlate(centered, centered, mode='full')
            acf = acf[acf.size // 2:]
            min_lag = int(fs * 60.0 / 180.0)
            max_lag = int(fs * 60.0 / 40.0)
            if max_lag > min_lag and acf.size > max_lag:
                lag_slice = acf[min_lag:max_lag]
                if lag_slice.size > 0:
                    best_lag = int(np.argmax(lag_slice)) + min_lag
                    if best_lag > 0:
                        bpm = 60.0 * fs / float(best_lag)
                        if 40.0 <= bpm <= 180.0:
                            return float(bpm)

            # Fallback to dominant frequency in plausible HR band.
            freqs, power = signal.welch(
                filtered,
                fs=fs,
                nperseg=min(1024, filtered.size),
            )
            band = (freqs >= lo_hz) & (freqs <= hi_hz)
            if not np.any(band):
                return None
            band_freqs = freqs[band]
            band_power = power[band]
            if band_power.size == 0:
                return None
            dominant_hz = float(band_freqs[int(np.argmax(band_power))])
            bpm = dominant_hz * 60.0
            if bpm < 40.0 or bpm > 180.0:
                return None
            return float(bpm)
        except Exception as e:
            logger.error(f"PPG heart rate estimation failed: {str(e)}")
            return None

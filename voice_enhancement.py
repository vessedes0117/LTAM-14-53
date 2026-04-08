# voice_enhancement.py
import numpy as np
from scipy.signal import butter, filtfilt, iirpeak, iirnotch

# ══════════════════════════════════════════════════════════════════
#  HÀM CÔNG KHAI
# ══════════════════════════════════════════════════════════════════
def enhance_voice(audio_data, sample_rate,
                  bass_gain=0.0, mid_gain=1.0, treble_gain=0.0,
                  presence_boost=True, de_essing=True):
    """
    Tăng cường giọng nói qua 4 tầng xử lý nối tiếp.
    """
    print("Đang tăng cường giọng nói...")
    audio = audio_data.copy().astype(np.float64)
    
    # Lưu lại peak gốc để chuẩn hóa về sau, tránh clipping
    original_peak = np.max(np.abs(audio)) + 1e-10

    # ── Tầng 1: High-pass 80Hz ────────────────────────────────────
    audio = _apply_highpass(audio, cutoff=80.0, fs=sample_rate)
    
    # ── Tầng 2: EQ 3 band (Đã sửa lỗi tính toán Mid) ─────────────
    audio = _apply_3band_eq(audio, sample_rate,
                            bass_gain, mid_gain, treble_gain)
    
    # ── Tầng 3: Presence boost ────────────────────────────────────
    if presence_boost:
        audio = _apply_presence_boost(audio, sample_rate)
        
    # ── Tầng 4: De-essing ─────────────────────────────────────────
    if de_essing:
        audio = _apply_deessing(audio, sample_rate)
        
    # ── Normalize về biên độ gốc ──────────────────────────────────
    current_peak = np.max(np.abs(audio)) + 1e-10
    audio        = audio * (original_peak / current_peak)
    
    print("Tăng cường giọng nói hoàn tất!")
    return audio.astype(np.float32)

# ══════════════════════════════════════════════════════════════════
#  TẦNG 1 — HIGH-PASS
# ══════════════════════════════════════════════════════════════════
def _apply_highpass(audio, cutoff, fs, order=5):
    """Cắt tần số dưới cutoff Hz — loại bỏ rumble/hum."""
    nyq = 0.5 * fs
    b, a = butter(order, cutoff / nyq, btype='high')
    return filtfilt(b, a, audio)

# ══════════════════════════════════════════════════════════════════
#  TẦNG 2 — EQ 3 BAND (ĐÃ SỬA LỖI)
# ══════════════════════════════════════════════════════════════════
def _apply_3band_eq(audio, fs, bass_gain, mid_gain, treble_gain):
    """
    EQ 3 band chuẩn xác:
    - Low  : Lowpass 300Hz
    - High : Highpass 3000Hz
    - Mid  : Bandpass 300Hz - 3000Hz (Dùng bộ lọc riêng thay vì phép trừ)
    """
    nyq = 0.5 * fs
    
    # Low band (Bass): 0 – 300Hz
    b_low, a_low   = butter(4, 300.0 / nyq, btype='low')
    low_band       = filtfilt(b_low, a_low, audio)
    
    # High band (Treble): 3000Hz – Nyquist
    b_high, a_high = butter(4, 3000.0 / nyq, btype='high')
    high_band      = filtfilt(b_high, a_high, audio)
    
    # Mid band: Sử dụng Bandpass filter chính xác thay vì (audio - low - high)
    # Điều này tránh hiện tượng triệt tiêu tần số và méo tiếng
    b_mid, a_mid   = butter(4, [300.0, 3000.0], btype='band', fs=fs)
    mid_band       = filtfilt(b_mid, a_mid, audio)

    # Trộn với gain
    output = (low_band  * bass_gain + 
              mid_band  * mid_gain + 
              high_band * treble_gain)
    return output

# ══════════════════════════════════════════════════════════════════
#  TẦNG 3 — PRESENCE BOOST
# ══════════════════════════════════════════════════════════════════
def _apply_presence_boost(audio, fs, center_hz=3500.0,
                          gain_db=4.0, Q=1.2):
    """Presence boost: tăng nhẹ vùng 2–5kHz."""
    nyq    = 0.5 * fs
    w0     = center_hz / nyq
    w0     = np.clip(w0, 0.01, 0.99)
    gain_linear = 10 ** (gain_db / 20.0)
    b, a   = iirpeak(w0, Q / gain_linear)
    boosted = filtfilt(b, a, audio)
    # Trộn 60% boost + 40% gốc để tránh quá chói
    return audio * 0.4 + boosted * 0.6

# ══════════════════════════════════════════════════════════════════
#  TẦNG 4 — DE-ESSING
# ══════════════════════════════════════════════════════════════════
def _apply_deessing(audio, fs, center_hz=7500.0,
                    reduction_db=6.0, Q=2.0):
    """De-essing: giảm sibilance (âm "s", "sh", "ch" bị chói)."""
    nyq = 0.5 * fs
    if center_hz >= nyq:
        center_hz = nyq * 0.85
    w0 = center_hz / nyq
    w0 = np.clip(w0, 0.01, 0.99)
    b, a    = iirnotch(w0, Q)
    notched = filtfilt(b, a, audio)
    mix = 10 ** (-reduction_db / 20.0)
    return audio * (1 - mix) + notched * mix
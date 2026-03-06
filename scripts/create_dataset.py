import argparse
import os
import sys
import numpy as np
import pandas as pd
import pickle
from scipy.signal import butter, filtfilt
from datetime import timedelta


def find_file(folder, keywords, exclude=None):
    for f in os.listdir(folder):
        f_low = f.lower()
        if all(k in f_low for k in keywords):
            if exclude and any(e in f_low for e in exclude):
                continue
            return os.path.join(folder, f)
    return None


def get_files(folder):
    files = {}
    files['flow'] = find_file(folder, ['flow'], exclude=['event'])
    files['thorac'] = find_file(folder, ['thorac'])
    files['spo2'] = find_file(folder, ['spo2'])
    files['events'] = find_file(folder, ['flow', 'event'])
    for k, v in files.items():
        if v is None:
            print(f"  Warning: couldn't find {k} file in {folder}")
    return files


def load_signal(filepath):
    meta = {}
    data_started = False
    timestamps = []
    values = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not data_started:
                if line.startswith('Sample Rate:'):
                    meta['fs'] = int(line.split(':',1)[1].strip())
                elif line == 'Data:':
                    data_started = True
                continue
            if not line or ';' not in line:
                continue
            parts = line.split(';')
            ts = pd.to_datetime(parts[0].strip(), format='%d.%m.%Y %H:%M:%S,%f')
            val = float(parts[1].strip())
            timestamps.append(ts)
            values.append(val)
    return pd.DataFrame({'timestamp': timestamps, 'value': values}), meta


def load_events(filepath):
    events = []
    past_header = False
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not past_header:
                if any(line.startswith(p) for p in ['Signal ID:', 'Start Time:', 'Unit:', 'Signal Type:']):
                    continue
                if line == '':
                    past_header = True
                continue
            if not line:
                continue
            parts = line.split(';')
            timerange = parts[0].strip()
            duration = int(parts[1].strip())
            event_type = parts[2].strip()
            sleep_stage = parts[3].strip() if len(parts) > 3 else ''
            t_parts = timerange.split('-')
            start = pd.to_datetime(t_parts[0].strip(), format='%d.%m.%Y %H:%M:%S,%f')
            end_time = pd.to_datetime(t_parts[1].strip(), format='%H:%M:%S,%f')
            end = start.replace(hour=end_time.hour, minute=end_time.minute,
                               second=end_time.second, microsecond=end_time.microsecond)
            if end < start:
                end += timedelta(days=1)
            events.append({
                'start': start, 'end': end,
                'duration': duration, 'event_type': event_type,
                'sleep_stage': sleep_stage
            })
    return pd.DataFrame(events)


def apply_bandpass(signal, fs, low=0.17, high=0.4, order=4):
    nyq = fs / 2.0
    b, a = butter(order, [low/nyq, high/nyq], btype='band')
    padlen = min(3 * max(len(b), len(a)), len(signal) - 1)
    return filtfilt(b, a, signal, padlen=padlen)


def make_windows(timestamps, values, fs, window_sec=30, overlap=0.5):
    samples_per_win = int(window_sec * fs)
    step = int(samples_per_win * (1 - overlap))
    windows = []
    for i in range(0, len(values) - samples_per_win + 1, step):
        windows.append({
            'start': timestamps[i],
            'end': timestamps[i + samples_per_win - 1],
            'values': values[i : i + samples_per_win]
        })
    return windows


def get_window_label(win_start, win_end, events_df, threshold=0.5):
    if events_df.empty:
        return 'Normal'
    best_label = 'Normal'
    best_overlap = 0
    for _, evt in events_df.iterrows():
        ov_start = max(win_start, evt['start'])
        ov_end = min(win_end, evt['end'])
        if ov_start < ov_end:
            overlap_sec = (ov_end - ov_start).total_seconds()
            event_sec = (evt['end'] - evt['start']).total_seconds()
            if event_sec > 0 and (overlap_sec / event_sec) > threshold:
                if overlap_sec > best_overlap:
                    best_overlap = overlap_sec
                    best_label = evt['event_type']
    return best_label


def process_participant(folder, name):
    print(f"\n--- Processing {name} ---")
    files = get_files(folder)

    flow_df, flow_meta = load_signal(files['flow'])
    thorac_df, thorac_meta = load_signal(files['thorac'])
    spo2_df, spo2_meta = load_signal(files['spo2'])
    events_df = load_events(files['events'])

    flow_fs = flow_meta['fs']
    thorac_fs = thorac_meta['fs']
    spo2_fs = spo2_meta['fs']

    print(f"  flow: {len(flow_df)} samples @ {flow_fs}Hz")
    print(f"  thorac: {len(thorac_df)} samples @ {thorac_fs}Hz")
    print(f"  spo2: {len(spo2_df)} samples @ {spo2_fs}Hz")
    print(f"  {len(events_df)} events")

    print("  filtering...")
    flow_filt = apply_bandpass(flow_df['value'].values.astype(np.float64), flow_fs)
    thorac_filt = apply_bandpass(thorac_df['value'].values.astype(np.float64), thorac_fs)
    spo2_filt = apply_bandpass(spo2_df['value'].values.astype(np.float64), spo2_fs)

    print("  windowing...")
    flow_wins = make_windows(flow_df['timestamp'].values, flow_filt, flow_fs)
    thorac_wins = make_windows(thorac_df['timestamp'].values, thorac_filt, thorac_fs)
    spo2_wins = make_windows(spo2_df['timestamp'].values, spo2_filt, spo2_fs)

    print(f"  got {len(flow_wins)} flow windows, {len(thorac_wins)} thorac, {len(spo2_wins)} spo2")

    n_windows = min(len(flow_wins), len(thorac_wins))
    rows = []

    for i in range(n_windows):
        fw = flow_wins[i]
        tw = thorac_wins[i]
        win_start = pd.Timestamp(fw['start'])
        win_end = pd.Timestamp(fw['end'])

        mask = (spo2_df['timestamp'] >= win_start) & (spo2_df['timestamp'] <= win_end)
        spo2_data = spo2_filt[mask.values] if mask.any() else np.array([])

        target_len = 30 * spo2_fs
        if len(spo2_data) < target_len:
            if len(spo2_data) > 0:
                spo2_data = np.pad(spo2_data, (0, target_len - len(spo2_data)), mode='edge')
            else:
                spo2_data = np.zeros(target_len)
        else:
            spo2_data = spo2_data[:target_len]

        label = get_window_label(win_start, win_end, events_df)

        rows.append({
            'participant': name,
            'window_idx': i,
            'window_start': win_start,
            'window_end': win_end,
            'flow_signal': fw['values'],
            'thorac_signal': tw['values'],
            'spo2_signal': spo2_data,
            'label': label
        })

    labels = pd.Series([r['label'] for r in rows])
    print(f"  labels: {dict(labels.value_counts())}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-in_dir', required=True)
    parser.add_argument('-out_dir', required=True)
    args = parser.parse_args()

    if not os.path.isdir(args.in_dir):
        print(f"Error: {args.in_dir} not found")
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)

    participants = sorted([d for d in os.listdir(args.in_dir)
                          if os.path.isdir(os.path.join(args.in_dir, d)) and d.startswith('AP')])

    print(f"Found {len(participants)} participants: {participants}")

    all_data = []
    for p in participants:
        rows = process_participant(os.path.join(args.in_dir, p), p)
        all_data.extend(rows)

    print(f"\n=== Total: {len(all_data)} windows ===")
    all_labels = pd.Series([r['label'] for r in all_data])
    print(f"Label distribution:\n{all_labels.value_counts()}")

    pkl_path = os.path.join(args.out_dir, 'breathing_dataset.pkl')
    with open(pkl_path, 'wb') as f:
        pickle.dump(all_data, f)
    print(f"\nSaved to {pkl_path}")

    csv_rows = []
    for r in all_data:
        csv_rows.append({
            'participant': r['participant'],
            'window_idx': r['window_idx'],
            'window_start': r['window_start'],
            'window_end': r['window_end'],
            'label': r['label'],
            'flow_mean': np.mean(r['flow_signal']),
            'flow_std': np.std(r['flow_signal']),
            'thorac_mean': np.mean(r['thorac_signal']),
            'thorac_std': np.std(r['thorac_signal']),
            'spo2_mean': np.mean(r['spo2_signal']),
            'spo2_min': np.min(r['spo2_signal']),
        })
    csv_path = os.path.join(args.out_dir, 'breathing_dataset.csv')
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    print(f"Saved CSV summary to {csv_path}")


if __name__ == '__main__':
    main()

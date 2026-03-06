import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from datetime import datetime, timedelta


def find_file(folder, keywords, exclude=None):
    for f in os.listdir(folder):
        f_low = f.lower()
        if all(k in f_low for k in keywords):
            if exclude and any(e in f_low for e in exclude):
                continue
            return os.path.join(folder, f)
    return None


def get_participant_files(folder):
    files = {}
    files['flow'] = find_file(folder, ['flow'], exclude=['event'])
    files['thorac'] = find_file(folder, ['thorac'])
    files['spo2'] = find_file(folder, ['spo2'])
    files['events'] = find_file(folder, ['flow', 'event'])
    files['sleep'] = find_file(folder, ['sleep', 'profile'])
    for k, v in files.items():
        if v is None:
            print(f"Warning: couldn't find {k} file in {folder}")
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
                elif line.startswith('Signal Type:'):
                    meta['type'] = line.split(':',1)[1].strip()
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
    df = pd.DataFrame({'timestamp': timestamps, 'value': values})
    return df, meta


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


def load_sleep_profile(filepath):
    records = []
    past_header = False
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not past_header:
                if any(line.startswith(p) for p in ['Signal ID:', 'Start Time:', 'Unit:',
                       'Signal Type:', 'Events list:', 'Rate:']):
                    continue
                if line == '':
                    past_header = True
                continue
            if not line:
                continue
            parts = line.split(';')
            ts = pd.to_datetime(parts[0].strip(), format='%d.%m.%Y %H:%M:%S,%f')
            stage = parts[1].strip()
            records.append({'timestamp': ts, 'stage': stage})
    return pd.DataFrame(records)


EVENT_COLORS = {
    'Hypopnea': '#F2A55D',
    'Obstructive Apnea': '#EF8636',
    'Mixed Apnea': '#D4724A',
    'Central Apnea': '#5B9BD5',
    'Body event': '#AAAAAA',
}

STAGE_MAP = {
    'Wake': 5, 'REM': 4, 'N1': 3, 'N2': 2, 'N3': 1, 'N4': 0,
    'Movement': 5, 'A': 5
}
STAGE_LABELS = ['N4', 'N3', 'N2', 'N1', 'REM', 'Wake']


def overlay_events(ax, events_df):
    if events_df.empty:
        return
    for _, evt in events_df.iterrows():
        color = EVENT_COLORS.get(evt['event_type'], '#AAAAAA')
        ax.axvspan(evt['start'], evt['end'], alpha=0.35, color=color, linewidth=0)


def smooth_and_downsample(values, timestamps, smooth_window, ds_factor):
    if smooth_window > 1:
        kernel = np.ones(smooth_window) / smooth_window
        values = np.convolve(values, kernel, mode='same')
    return timestamps[::ds_factor], values[::ds_factor]


def make_visualization(participant_folder, out_dir='Visualizations'):
    name = os.path.basename(participant_folder.rstrip('/'))
    print(f"Processing {name}...")

    files = get_participant_files(participant_folder)

    print("  loading signals...")
    flow_df, flow_meta = load_signal(files['flow'])
    thorac_df, thorac_meta = load_signal(files['thorac'])
    spo2_df, spo2_meta = load_signal(files['spo2'])
    events_df = load_events(files['events'])
    sleep_df = load_sleep_profile(files['sleep'])

    print(f"  flow: {len(flow_df)} samples @ {flow_meta['fs']}Hz")
    print(f"  thorac: {len(thorac_df)} samples @ {thorac_meta['fs']}Hz")
    print(f"  spo2: {len(spo2_df)} samples @ {spo2_meta['fs']}Hz")
    print(f"  events: {len(events_df)}")

    flow_fs = flow_meta['fs']
    thorac_fs = thorac_meta['fs']

    flow_ts, flow_vals = smooth_and_downsample(
        flow_df['value'].values, flow_df['timestamp'].values, flow_fs * 2, flow_fs * 4)
    thorac_ts, thorac_vals = smooth_and_downsample(
        thorac_df['value'].values, thorac_df['timestamp'].values, thorac_fs * 2, thorac_fs * 4)
    spo2_ts, spo2_vals = smooth_and_downsample(
        spo2_df['value'].values, spo2_df['timestamp'].values, 8, 4)

    SIGNAL_BLUE = '#3B76AF'

    fig, axes = plt.subplots(4, 1, figsize=(20, 12), sharex=True,
                             gridspec_kw={'height_ratios': [3, 3, 2, 1.5],
                                          'hspace': 0.15})

    fig.suptitle(f'Participant {name} - Sleep Study\n'
                 f'{flow_df["timestamp"].iloc[0].strftime("%d/%m/%Y %H:%M")} to '
                 f'{flow_df["timestamp"].iloc[-1].strftime("%d/%m/%Y %H:%M")}',
                 fontsize=13, fontweight='bold', y=0.98)

    ax = axes[0]
    ax.plot(flow_ts, flow_vals, color=SIGNAL_BLUE, linewidth=0.6)
    ax.set_ylabel('Nasal Airflow')
    ax.set_title('Nasal Airflow', fontsize=10, loc='left', pad=4)
    ax.grid(True, alpha=0.15, linewidth=0.5)
    ax.tick_params(labelsize=8)
    overlay_events(ax, events_df)

    ax = axes[1]
    ax.plot(thorac_ts, thorac_vals, color=SIGNAL_BLUE, linewidth=0.6)
    ax.set_ylabel('Thoracic')
    ax.set_title('Thoracic Movement', fontsize=10, loc='left', pad=4)
    ax.grid(True, alpha=0.15, linewidth=0.5)
    ax.tick_params(labelsize=8)
    overlay_events(ax, events_df)

    ax = axes[2]
    ax.plot(spo2_ts, spo2_vals, color=SIGNAL_BLUE, linewidth=0.8)
    ax.set_ylabel('SpO2 (%)')
    ax.set_title('SpO2', fontsize=10, loc='left', pad=4)
    ax.grid(True, alpha=0.15, linewidth=0.5)
    ax.tick_params(labelsize=8)
    ax.axhline(y=90, color='#D94444', linestyle='--', alpha=0.5, linewidth=0.7)
    overlay_events(ax, events_df)

    ax = axes[3]
    if not sleep_df.empty:
        sleep_num = sleep_df['stage'].map(STAGE_MAP).fillna(5)
        ax.step(sleep_df['timestamp'], sleep_num, where='post', color='#6B4C9A', linewidth=1.0)
        ax.set_yticks(range(6))
        ax.set_yticklabels(STAGE_LABELS, fontsize=8)
        ax.set_ylim(-0.5, 5.5)
        ax.invert_yaxis()
    ax.set_ylabel('Sleep Stage')
    ax.set_title('Hypnogram', fontsize=10, loc='left', pad=4)
    ax.grid(True, alpha=0.15, linewidth=0.5)
    ax.set_xlabel('Time')
    ax.tick_params(labelsize=8)

    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=8)

    for a in axes:
        for spine in a.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color('#333333')

    legend_patches = []
    for etype, color in EVENT_COLORS.items():
        if not events_df.empty and etype in events_df['event_type'].values:
            legend_patches.append(Patch(facecolor=color, alpha=0.4, label=etype))
    if legend_patches:
        fig.legend(handles=legend_patches, loc='upper right', title='Events',
                   bbox_to_anchor=(0.98, 0.94), fontsize=8, title_fontsize=9,
                   framealpha=0.9, edgecolor='#CCCCCC')

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    os.makedirs(out_dir, exist_ok=True)
    outpath = os.path.join(out_dir, f'{name}_visualization.pdf')
    fig.savefig(outpath, format='pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved to {outpath}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-name', required=True)
    parser.add_argument('-out_dir', default='Visualizations')
    args = parser.parse_args()
    if not os.path.isdir(args.name):
        print(f"Error: {args.name} not found")
        sys.exit(1)
    make_visualization(args.name, args.out_dir)

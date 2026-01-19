"""
Data preprocessing for PhysioNet EEG Motor Imagery data.
Converts raw EDF files to preprocessed numpy arrays ready for training.
"""

import os
import numpy as np
import mne
from tqdm import tqdm
import pickle
from sklearn.model_selection import train_test_split

def load_edf_file(filepath):
    """Load a single EDF file using MNE."""
    try:
        raw = mne.io.read_raw_edf(filepath, preload=True, verbose=False)
        return raw
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

def preprocess_eeg_data(raw, target_length=480):
    """
    Preprocess raw EEG data.
    
    Args:
        raw: MNE Raw object
        target_length: Target length in samples (480 = 3 seconds at 160 Hz)
    
    Returns:
        Preprocessed data array
    """
    # Apply bandpass filter (mu and beta bands for motor imagery)
    raw.filter(l_freq=8.0, h_freq=30.0, verbose=False)
    
    # Get data
    data = raw.get_data()
    
    # Standardize each channel
    data = (data - data.mean(axis=1, keepdims=True)) / (data.std(axis=1, keepdims=True) + 1e-8)
    
    return data

def extract_trials(raw, annotations, trial_length=3.0):
    """
    Extract trials from continuous EEG recording.
    
    Args:
        raw: MNE Raw object
        annotations: Event annotations
        trial_length: Length of each trial in seconds
    
    Returns:
        trials: List of trial data arrays
        labels: List of labels for each trial
    """
    trials = []
    labels = []
    
    sfreq = raw.info['sfreq']
    trial_samples = int(trial_length * sfreq)
    
    # Get events from annotations
    events, event_dict = mne.events_from_annotations(raw, verbose=False)
    
    # PhysioNet event codes:
    # T0: Rest (eyes open or closed)
    # T1: Left fist
    # T2: Right fist  
    # T3: Both fists
    # T4: Both feet
    
    # Map to our 4 classes
    label_mapping = {
        'T1': 0,  # Left hand
        'T2': 1,  # Right hand  
        'T4': 2,  # Both feet
        'T0': 3,  # Rest
    }
    
    for event in events:
        onset_sample = event[0]
        event_id = event[2]
        
        # Find which label this event corresponds to
        event_label = None
        for key, val in event_dict.items():
            if val == event_id and any(t in key for t in ['T0', 'T1', 'T2', 'T4']):
                for t_code in ['T0', 'T1', 'T2', 'T4']:
                    if t_code in key:
                        event_label = t_code
                        break
        
        if event_label and event_label in label_mapping:
            # Extract trial data
            end_sample = onset_sample + trial_samples
            
            if end_sample <= raw.n_times:
                trial_data = raw.get_data(start=onset_sample, stop=end_sample)
                trials.append(trial_data)
                labels.append(label_mapping[event_label])
    
    return trials, labels

def process_subject(subject_id, data_dir='data/physionet'):
    """
    Process all runs for a single subject.
    
    Args:
        subject_id: Subject number (1-109)
        data_dir: Directory containing raw EDF files
    
    Returns:
        all_trials: Array of shape (n_trials, n_channels, n_samples)
        all_labels: Array of labels
    """
    subject_str = f"S{subject_id:03d}"
    
    # Motor imagery runs: 03-14
    runs = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    
    all_trials = []
    all_labels = []
    
    for run in runs:
        run_str = f"R{run:02d}"
        filepath = os.path.join(data_dir, f"{subject_str}{run_str}.edf")
        
        if not os.path.exists(filepath):
            continue
        
        # Load EDF file
        raw = load_edf_file(filepath)
        if raw is None:
            continue
        
        # Apply bandpass filter (mu and beta bands for motor imagery)
        raw.filter(l_freq=8.0, h_freq=30.0, verbose=False)
        
        # Extract trials (raw object still has annotations)
        trials, labels = extract_trials(raw, raw.annotations)
        
        all_trials.extend(trials)
        all_labels.extend(labels)
    
    if all_trials:
        all_trials = np.array(all_trials)
        all_labels = np.array(all_labels)
        return all_trials, all_labels
    else:
        return None, None

def preprocess_dataset(data_dir='data/physionet', output_dir='data/processed', num_subjects=10):
    """
    Preprocess entire dataset.
    
    Args:
        data_dir: Directory containing raw EDF files
        output_dir: Directory to save processed data
        num_subjects: Number of subjects to process
    """
    print("="*70)
    print("PhysioNet EEG Data Preprocessing")
    print("="*70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    all_X = []
    all_y = []
    all_subjects = []
    
    print(f"\n🔄 Processing {num_subjects} subjects...")
    
    for subject_id in tqdm(range(1, num_subjects + 1), desc="Subjects"):
        trials, labels = process_subject(subject_id, data_dir)
        
        if trials is not None:
            all_X.append(trials)
            all_y.append(labels)
            all_subjects.extend([subject_id] * len(labels))
    
    # Concatenate all data
    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    subjects = np.array(all_subjects)
    
    print(f"\n📊 Dataset Statistics:")
    print(f"   Total trials: {len(X)}")
    print(f"   Shape: {X.shape}")
    print(f"   Classes: {np.unique(y)}")
    print(f"   Class distribution: {np.bincount(y)}")
    
    # Split data: train/val/test
    print("\n✂️  Splitting data...")
    
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test, subj_temp, subj_test = train_test_split(
        X, y, subjects, test_size=0.15, random_state=42, stratify=y
    )
    
    # Second split: train vs val
    X_train, X_val, y_train, y_val, subj_train, subj_val = train_test_split(
        X_temp, y_temp, subj_temp, test_size=0.176, random_state=42, stratify=y_temp
    )  # 0.176 of 0.85 ≈ 0.15 of total
    
    print(f"   Train: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
    print(f"   Val:   {len(X_val)} samples ({len(X_val)/len(X)*100:.1f}%)")
    print(f"   Test:  {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
    
    # Save processed data
    print(f"\n💾 Saving processed data to {output_dir}...")
    
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(output_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(output_dir, 'y_val.npy'), y_val)
    np.save(os.path.join(output_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(output_dir, 'y_test.npy'), y_test)
    
    # Save metadata
    metadata = {
        'num_samples': len(X),
        'num_channels': X.shape[1],
        'num_timepoints': X.shape[2],
        'num_classes': len(np.unique(y)),
        'class_names': ['Left Hand', 'Right Hand', 'Both Feet', 'Rest'],
        'train_size': len(X_train),
        'val_size': len(X_val),
        'test_size': len(X_test),
    }
    
    with open(os.path.join(output_dir, 'metadata.pkl'), 'wb') as f:
        pickle.dump(metadata, f)
    
    print("✅ Preprocessing complete!")
    print(f"📁 Processed data saved to: {os.path.abspath(output_dir)}")
    
    return X_train, y_train, X_val, y_val, X_test, y_test

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess PhysioNet EEG data')
    parser.add_argument('--num_subjects', type=int, default=10,
                       help='Number of subjects to process')
    parser.add_argument('--data_dir', type=str, default='data/physionet',
                       help='Directory with raw EDF files')
    parser.add_argument('--output_dir', type=str, default='data/processed',
                       help='Directory to save processed data')
    
    args = parser.parse_args()
    
    print(f"\n⚙️  Configuration:")
    print(f"   Subjects: {args.num_subjects}")
    print(f"   Input: {args.data_dir}")
    print(f"   Output: {args.output_dir}\n")
    
    preprocess_dataset(args.data_dir, args.output_dir, args.num_subjects)

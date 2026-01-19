"""
Data download script for PhysioNet Motor Movement/Imagery Database.
Downloads EEG data for motor imagery BCI tasks.
"""

import os
import urllib.request
from tqdm import tqdm
import time

class DownloadProgressBar(tqdm):
    """Progress bar for downloads."""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_url(url, output_path):
    """Download a file with progress bar."""
    with DownloadProgressBar(unit='B', unit_scale=True,
                             miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=output_path,
                                   reporthook=t.update_to)

def download_physionet_data(data_dir='data/physionet', num_subjects=10):
    """
    Download PhysioNet Motor Movement/Imagery Database.
    
    Args:
        data_dir: Directory to save downloaded files
        num_subjects: Number of subjects to download (1-109). 
                     Use fewer for testing, all 109 for full dataset.
    
    Dataset Info:
        - 109 subjects performing motor imagery tasks
        - 4 classes: Left hand, Right hand, Both feet, Rest
        - 64 EEG channels
        - Tasks: Imagine moving left fist, right fist, both feet, or rest
    """
    
    print("="*70)
    print("PhysioNet Motor Movement/Imagery Database Downloader")
    print("="*70)
    
    # Create directory
    os.makedirs(data_dir, exist_ok=True)
    
    base_url = "https://physionet.org/files/eegmmidb/1.0.0/"
    
    # Download README and description files first
    print("\n📄 Downloading dataset documentation...")
    doc_files = ['RECORDS', 'SHA256SUMS.txt']
    for doc_file in doc_files:
        url = base_url + doc_file
        output = os.path.join(data_dir, doc_file)
        if not os.path.exists(output):
            try:
                download_url(url, output)
            except Exception as e:
                print(f"⚠️  Could not download {doc_file}: {e}")
    
    print(f"\n📊 Downloading data for {num_subjects} subjects...")
    print("Files per subject:")
    print("  - Runs 03, 07, 11: Motor imagery (left fist)")
    print("  - Runs 04, 08, 12: Motor imagery (right fist)")  
    print("  - Runs 05, 09, 13: Motor imagery (both feet)")
    print("  - Runs 06, 10, 14: Motor imagery (both fists)")
    
    # Download subject data
    successful_downloads = 0
    failed_downloads = []
    
    # Only download the motor imagery runs (03-14)
    runs_to_download = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    
    for subject in range(1, num_subjects + 1):
        subject_str = f"S{subject:03d}"
        print(f"\n👤 Subject {subject}/{num_subjects} ({subject_str})")
        
        for run in runs_to_download:
            run_str = f"R{run:02d}"
            filename = f"{subject_str}{run_str}.edf"
            url = f"{base_url}{subject_str}/{filename}"
            output_path = os.path.join(data_dir, filename)
            
            # Skip if already downloaded
            if os.path.exists(output_path):
                print(f"  ✓ {filename} (already exists)")
                successful_downloads += 1
                continue
            
            # Download with retry logic
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    download_url(url, output_path)
                    successful_downloads += 1
                    break
                except Exception as e:
                    if attempt < max_retries - 1:
                        print(f"  ⚠️  Retry {attempt + 1}/{max_retries} for {filename}")
                        time.sleep(2)
                    else:
                        print(f"  ❌ Failed to download {filename}: {e}")
                        failed_downloads.append(filename)
        
        # Small delay between subjects to be nice to the server
        time.sleep(0.5)
    
    # Summary
    print("\n" + "="*70)
    print("📥 DOWNLOAD SUMMARY")
    print("="*70)
    print(f"✅ Successful downloads: {successful_downloads}")
    print(f"❌ Failed downloads: {len(failed_downloads)}")
    
    if failed_downloads:
        print("\nFailed files:")
        for f in failed_downloads[:10]:  # Show first 10
            print(f"  - {f}")
        if len(failed_downloads) > 10:
            print(f"  ... and {len(failed_downloads) - 10} more")
    
    total_expected = num_subjects * len(runs_to_download)
    print(f"\n📊 Dataset completeness: {successful_downloads}/{total_expected} files")
    
    # Estimate size
    if successful_downloads > 0:
        sample_file = None
        for f in os.listdir(data_dir):
            if f.endswith('.edf'):
                sample_file = f
                break
        if sample_file:
            sample_size = os.path.getsize(os.path.join(data_dir, sample_file))
            estimated_total = (sample_size * successful_downloads) / (1024**2)
            print(f"💾 Estimated total size: {estimated_total:.1f} MB")
    
    print("\n✅ Download complete!")
    print(f"📁 Data saved to: {os.path.abspath(data_dir)}")
    print("\n💡 Next step: Run preprocessing script to prepare data for training")
    
    return successful_downloads, failed_downloads

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Download PhysioNet EEG Motor Imagery Dataset')
    parser.add_argument('--num_subjects', type=int, default=10,
                       help='Number of subjects to download (1-109). Use 10 for testing, 109 for full dataset.')
    parser.add_argument('--data_dir', type=str, default='data/physionet',
                       help='Directory to save downloaded files')
    
    args = parser.parse_args()
    
    print(f"\n⚙️  Configuration:")
    print(f"   Subjects: {args.num_subjects}")
    print(f"   Data directory: {args.data_dir}")
    print(f"\n⏱️  Estimated time: ~{args.num_subjects * 0.5:.1f} minutes")
    print(f"💾 Estimated size: ~{args.num_subjects * 15:.0f} MB\n")
    
    input("Press Enter to start download (or Ctrl+C to cancel)...")
    
    download_physionet_data(args.data_dir, args.num_subjects)

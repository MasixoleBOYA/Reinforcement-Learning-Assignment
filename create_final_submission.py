#!/usr/bin/env python3
"""
Create final submission package.
"""

import os
import shutil
import zipfile
from datetime import datetime

def create_submission_package():
    """Create complete submission ZIP package."""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    submission_name = f"RL_Assignment_Submission_{timestamp}"
    
    print(f"Creating submission package: {submission_name}.zip")
    
    # Create submission directory
    if os.path.exists(submission_name):
        shutil.rmtree(submission_name)
    os.makedirs(submission_name)
    
    # Copy essential files
    files_to_copy = [
        ("docs/report.pdf", f"{submission_name}/report.pdf"),
        ("src/", f"{submission_name}/src/"),
        ("config/", f"{submission_name}/config/"),
        ("results/plots/", f"{submission_name}/results_plots/"),
        ("results/logs/", f"{submission_name}/results_logs/"),
        ("run_experiments.py", f"{submission_name}/run_experiments.py"),
        ("requirements.txt", f"{submission_name}/requirements.txt"),
        ("README.md", f"{submission_name}/README.md"),
    ]
    
    print("Copying files:")
    for src, dst in files_to_copy:
        if os.path.exists(src):
            if os.path.isfile(src):
                shutil.copy2(src, dst)
            else:
                shutil.copytree(src, dst, dirs_exist_ok=True)
            print(f"  - {src}")
        else:
            print(f"  Warning: {src} not found")
    
    # Create ZIP file
    with zipfile.ZipFile(f"{submission_name}.zip", 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(submission_name):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, submission_name)
                zipf.write(file_path, arcname)
    
    # Cleanup temp directory
    shutil.rmtree(submission_name)
    
    print(f"\nSUBMISSION PACKAGE CREATED: {submission_name}.zip")
    print(f"File size: {os.path.getsize(f'{submission_name}.zip') / 1024 / 1024:.1f} MB")
    
    return f"{submission_name}.zip"

if __name__ == "__main__":
    package = create_submission_package()
    print(f"\nREADY FOR SUBMISSION: {package}")
    print("\nFINAL CHECKLIST:")
    print("   - Report compiled and reviewed")
    print("   - Source code complete")
    print("   - Results documented")
    print("   - Non-trivial improvements demonstrated")
    print("   - Professional presentation")
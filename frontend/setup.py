"""Quick setup script for the frontend system."""
import os
import sys
import subprocess
from pathlib import Path

def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"► {description}")
    print(f"{'='*60}")
    try:
        result = subprocess.run(cmd, shell=True, check=True)
        print(f"✓ {description} - Success")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} - Failed")
        print(f"Error: {e}")
        return False

def setup():
    """Set up the frontend system."""
    print("\n" + "="*60)
    print("ECG MONITORING FRONTEND - SETUP")
    print("="*60)
    
    # Get base directory
    base_dir = Path(__file__).parent
    
    # Create directories
    print("\nCreating log directories...")
    log_dir = base_dir / "backend" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    print("✓ Directories created")
    
    # Install backend dependencies
    print("\nInstalling backend dependencies...")
    backend_dir = base_dir / "backend"
    if not run_command(f"cd {backend_dir} && pip install -r requirements.txt", "Backend dependencies"):
        print("Warning: Backend dependency installation had issues")
    
    # Install admin app dependencies
    print("\nInstalling admin app dependencies...")
    admin_dir = base_dir / "admin_app"
    if not run_command(f"cd {admin_dir} && pip install -r requirements.txt", "Admin app dependencies"):
        print("Warning: Admin app dependency installation had issues")
    
    # Install patient app dependencies
    print("\nInstalling patient app dependencies...")
    patient_dir = base_dir / "patient_app"
    if not run_command(f"cd {patient_dir} && pip install -r requirements.txt", "Patient app dependencies"):
        print("Warning: Patient app dependency installation had issues")
    
    print("\n" + "="*60)
    print("SETUP COMPLETE!")
    print("="*60)
    print("\nNext steps:")
    print("1. Edit config.py with your settings (email, database, etc.)")
    print("2. Start backend:     python frontend/backend/app.py")
    print("3. Start admin app:   python frontend/admin_app/admin_dashboard.py")
    print("4. Start patient app: python frontend/patient_app/patient_app.py")
    print("\nSee README.md for detailed instructions")

if __name__ == "__main__":
    setup()

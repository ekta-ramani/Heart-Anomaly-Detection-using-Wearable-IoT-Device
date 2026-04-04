#!/bin/bash
# Quick setup script for macOS/Linux
# This script sets up the virtual environment and installs dependencies

echo ""
echo "========================================"
echo "  Heart Anomaly Detection Setup"
echo "========================================"
echo ""

# Check if Python 3.8+ is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed"
    echo "Please install Python 3.8+ from https://www.python.org/"
    exit 1
fi

# Create virtual environment
echo "Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "Virtual environment created."
else
    echo "Virtual environment already exists."
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install requirements
echo "Installing dependencies..."
pip install --upgrade pip >/dev/null 2>&1
pip install -q -r requirements.txt
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install requirements"
    exit 1
fi

# Create .env from template if needed
if [ ! -f ".env" ]; then
    echo "Creating .env from template..."
    cp .env.example .env
    echo ""
    echo ">>> IMPORTANT: Edit .env with your email settings <<<"
    echo ">>> See INSTALLATION.md for Gmail setup instructions <<<"
    echo ""
fi

echo ""
echo "========================================"
echo "  Setup Complete!"
echo "========================================"
echo ""
echo "Next steps:"
echo "1. Edit .env file with your SMTP settings (especially MAIL_PASSWORD)"
echo "2. Start backend: cd frontend/backend && python app.py"
echo "3. In new terminal: python demo_simulator_app.py"
echo "4. In new terminal: cd frontend/patient_app && python patient_app.py"
echo ""
echo "For more info, see:"
echo "- README.md (overview)"
echo "- INSTALLATION.md (detailed setup)"
echo "- HOW_TO_RUN.md (command reference)"
echo ""

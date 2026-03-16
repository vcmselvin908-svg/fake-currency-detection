@echo off
echo ============================================
echo   Fake Currency Detection System (Flask)
echo   Installing dependencies...
echo ============================================
echo.
python -m pip install --upgrade pip
python -m pip install flask tensorflow opencv-python pillow numpy matplotlib seaborn scikit-learn werkzeug
echo.
echo ============================================
echo   Done! Next steps:
echo ============================================
echo.
echo 1. Add images to dataset\real\ and dataset\fake\
echo    OR run: python generate_dummy_data.py
echo.
echo 2. Train:  python -m src.train_model
echo.
echo 3. Run:    python app.py
echo    Open:   http://localhost:5000
echo.
pause

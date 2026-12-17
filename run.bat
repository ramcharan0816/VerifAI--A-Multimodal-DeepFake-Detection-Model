@echo off
echo =====================================================================
echo  VERIFAI - Image Analysis Demo
echo  Brand Identity: Emerald Trust / Midnight Cyber Intelligence
echo  Architecture: OpenCV HOG + scikit-learn Linear SVM + FastAPI
echo =====================================================================
echo.
cd /d "%~dp0backend"
echo [1/2] Initializing prototype weights and bundled sample images...
python init_model_and_samples.py
echo.
echo [2/2] Launching VerifAI FastAPI Forensic Server on http://localhost:8000 ...
python app.py
pause

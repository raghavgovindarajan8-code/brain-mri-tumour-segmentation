# Brain MRI Tumour Segmentation — Streamlit

## Files
- `app.py`: Streamlit interface, model architecture, preprocessing, sliding-window inference and Grad-CAM.
- `requirements.txt`: Python dependencies.

## Expected checkpoint
The app expects the existing notebook checkpoint at:

`C:\Users\<your-user>\Downloads\checkpoints\baseline_3d_unet_best.pth`

The checkpoint is not copied or modified.

## Input format
Upload one combined 4D NIfTI (`.nii` or `.nii.gz`) with shape `(X, Y, Z, 4)`.
The final axis must be ordered:
1. FLAIR
2. T1-weighted
3. T1-contrast enhanced (T1ce)
4. T2-weighted

This matches the input convention used by the training notebook.

## Install and run (Windows PowerShell)
```powershell
cd "$HOME\Downloads\checkpoint\streamlit"
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If you use a virtual environment, activate it before installing packages.

## Important
This is a research demonstration, not a clinically validated diagnostic system.

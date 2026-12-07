# Five single-image industrial inspection demos

These five scripts ask you to select ONE image through a file picker. No dataset or model training is required.

## Setup (Windows / VS Code terminal)

```bash
pip install -r requirements.txt
```

## Run

```bash
python 01_crack_detection.py
python 02_pcb_single_image_inspection.py
python 03_surface_defect_single_image.py
python 04_thermal_hotspot_single_image.py
python 05_weld_single_image_inspection.py
```

Each program opens a file picker. Choose the relevant image. Results are saved next to the selected image and shown in a window.

## Important limitations

- Crack and weld scripts mark image-processing candidates, not certified defects.
- PCB single-image screening is NOT true template matching. True comparison needs a known-good reference PCB plus the test PCB.
- Surface script highlights texture irregularities; actual defect-class classification needs a trained model and labelled data.
- Thermal script finds relatively bright regions; it does not calculate calibrated temperature in Celsius.
- These are educational demos, not safety-critical inspection systems.

For image selection, use a suitable input:
1. Concrete surface for crack detection
2. PCB photo for PCB visual screening
3. Metal surface for surface irregularity highlighting
4. Thermal/infrared image for hotspot screening
5. Weld radiograph/X-ray for weld candidate screening

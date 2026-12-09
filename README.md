# KALVETTU Binarisation Studio

A command-line batch processor for photographs and scans of ancient Tamil inscriptions. It applies three binarisation methods to every supported image in an input directory and saves each method's results separately, along with a JSON experiment record.

## Methods

- Otsu global thresholding
- Adaptive Mean thresholding
- Adaptive Gaussian thresholding

Adaptive thresholding uses a block size of 31 and C value of 10. Images are converted to grayscale before thresholding. Source files are never modified.

## Requirements

- Python 3.10 or newer
- Dependencies listed in `requirements.txt`

## Setup and run

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe process_images.py
```

By default, the script reads supported image files (`png`, `jpg`, `jpeg`, `tif`, `tiff`, and `bmp`) directly from the parent `samples` directory and writes results to `outputs` in this repository. It does not scan subdirectories.

To select other directories:

```powershell
.\.venv\Scripts\python.exe process_images.py --input-dir "C:\path\to\images" --output-dir "C:\path\to\results"
```

Results are grouped by method:

```text
outputs/
├── otsu/
├── adaptive_mean/
└── adaptive_gaussian/
```

Each method folder contains a binarized PNG and a matching JSON record for every successfully processed image. The record includes the source SHA-256, dimensions, method settings, OpenCV version, and Otsu threshold when applicable. The script continues past unreadable images, reports failures, and exits with a non-zero status if any image or output fails.

## Research note

These are visual preprocessing outputs, not OCR or character-recognition results. Thresholding and preprocessing can erase, distort, break, or merge genuine inscription strokes; inspect results before using them for research or model training.

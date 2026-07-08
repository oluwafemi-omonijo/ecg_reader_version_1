import cv2
from ecg_processor import ECGProcessor

image = cv2.imread("../sample_synthetic_ecg.png")

if image is None:
    raise FileNotFoundError("Could not load sample_synthetic_ecg.png")

processor = ECGProcessor(image)

result, peaks = processor.run()

print("=" * 60)
print("ECG PROCESSING SUCCESSFUL")
print("=" * 60)

print(result)
import os
import cv2
import pandas as pd
import numpy as np

# Paths
input_dir = "try"
output_dir = "tested"
csv_file = "project/csv_file.csv"

os.makedirs(output_dir, exist_ok=True)
os.makedirs("project", exist_ok=True)

rows = []

for fname in os.listdir(input_dir):
    img_path = os.path.join(input_dir, fname)

    if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    image = cv2.imread(img_path)
    if image is None:
        continue

    # Dummy loss (hackathon-style placeholder)
    loss = np.random.rand()

    rows.append({
        "Image": fname,
        "Loss": loss
    })

    # Save image (no detection, just copy for now)
    cv2.imwrite(os.path.join(output_dir, fname), image)

# Save CSV
df = pd.DataFrame(rows)
df.to_csv(csv_file, index=False)

print("CSV created successfully at", csv_file)
print("Images processed:", len(rows))

# Six solved-cube photos

The six images were decoded from the original solved-cube photo set, aligned to the repository's
centered 180 × 180 face grid, and saved as 320 × 240 JPEGs. The source photos
were taken outside the ESP32-S3 capture workflow.

The paths match the layout in the Rubiks-Cube-Solver repository at commit
f32c36957958923e6769a1d9162e28315c52573b. Each file is labeled by its parent color
folder under data/raw/. The cropper reads those folders and generates nine
32 × 32 sticker images per photo. The CSV in the original ZIP is an answer key
for manual comparisons.

Local verification exercised the repository's crop and dataset-loading logic
with Pillow handling image I/O and resizing. It produced 54 crops, nine per
color. Model training and prediction remain to be tested. With this batch
alone, the repository's split puts all six photos in validation.

Use these photos for a supplemental check of color recognition. For new
training captures, use the project's scripts/capture.py with the ESP32-S3,
line the solved faces up with the preview grid, and collect several photos per
color under varied lighting.

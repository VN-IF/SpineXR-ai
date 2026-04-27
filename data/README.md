# Data

This directory holds the VinDr-SpineXR dataset at three processing tiers. **None of the contents are committed to Git** — see `.gitignore` and the PhysioNet license below.

## Source

- **Dataset**: VinDr-SpineXR v1.0.0 — a chest X-ray dataset for vertebral abnormality detection, labeled by a panel of 3 radiologists who split the workload (each image is annotated by exactly one of them, not cross-validated).
- **Host**: PhysioNet — https://physionet.org/content/vindr-spinexr/1.0.0/
- **Size**: ~37 GB (10,468 DICOM images + CSV annotations + PDF + license).
- **Access**: **credentialed** — requires a PhysioNet account with a signed Data Use Agreement. Cannot be redistributed.

See [../docs/data_download.md](../docs/data_download.md) for download instructions.

## License

**PhysioNet Restricted Health Data License 1.5.0** — see [raw/LICENSE.txt](raw/LICENSE.txt).

Key constraints:
- Do not attempt to re-identify any individual or institution.
- **Do not share access to the data with anyone** — each collaborator must have their own PhysioNet credential.
- Data may only be used for the research purpose declared in the PhysioNet request.

## Structure

```
data/
├── raw/          ← IMMUTABLE. Downloaded from PhysioNet, never modified.
│   ├── annotations/{train,test}.csv
│   ├── train_images/*.dicom     (8,389 files)
│   ├── test_images/*.dicom      (2,078 files)
│   ├── LICENSE.txt
│   ├── SHA256SUMS.txt           ← checksums for integrity verification
│   └── supplemental_file_DICOM_tags_SpineXR.pdf
│
├── interim/      ← Intermediate artifacts (DICOM → JPG, YOLO labels, metadata).
│   ├── images/{train,test}/*.jpg
│   ├── labels/{train,test}/*.txt
│   ├── metadata_{train,test}.csv
│   └── annotations_normalized_{train,test}.csv
│
└── splits/       ← Path-list splits read by YOLOv8 (no image data, just text).
    ├── train.txt                ← image paths relative to data/, one per line
    ├── val.txt
    ├── test.txt
    └── split_info.json          ← seed, ratios, study lists, dataset SHA-256
```

## How it is built

```
raw/  --organize-->  raw/  --convert + labels-->  interim/  --split-->  splits/  --validate--> ready to train
```

One command: `make data`. Detailed rationale for every step is in [../docs/data_pipeline.md](../docs/data_pipeline.md).

## Verifying the download

After downloading `raw/`, run:

```bash
python scripts/verify_checksums.py          # verify all 10k files (slow, ~minutes)
python scripts/verify_checksums.py --fast   # verify only annotations + docs
```

The script hashes every file listed in `raw/SHA256SUMS.txt` with SHA-256 and reports missing or mismatched files. Exit code is non-zero if anything fails.

## Classes

7 lesion classes (bounding-box labels) + "No finding" (negative samples, empty label files):

| ID | Class |
|----|-------|
| 0 | Osteophytes |
| 1 | Disc space narrowing |
| 2 | Foraminal stenosis |
| 3 | Other lesions |
| 4 | Spondylolysthesis |
| 5 | Surgical implant |
| 6 | Vertebral collapse |

Declared in [../configs/data.yaml](../configs/data.yaml) (YOLO config) and [../src/spinexr/constants.py](../src/spinexr/constants.py) (Python constants).

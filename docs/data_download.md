# Downloading VinDr-SpineXR from PhysioNet

VinDr-SpineXR is **credentialed**: you cannot `pip install` or `curl` it anonymously. Each team member must have their own PhysioNet account — **do not share credentials or data files** (PhysioNet Restricted License).

## Prerequisites

1. Create a PhysioNet account: https://physionet.org/register/
2. Complete the CITI "Data or Specimens Only Research" training, then upload the completion certificate to your PhysioNet profile.
3. Go to https://physionet.org/content/vindr-spinexr/1.0.0/ → click **"Sign the data use agreement"** → wait for approval (usually same-day).
4. Once approved, the "Files" section of that page unlocks.

## Download — `wget` (recommended)

From the project root:

```bash
wget -r -N -c -np --user <YOUR_PHYSIONET_USERNAME> --ask-password \
  -P data/raw/ \
  https://physionet.org/files/vindr-spinexr/1.0.0/
```

This mirrors the PhysioNet directory tree into `data/raw/physionet.org/files/vindr-spinexr/1.0.0/`. Move or symlink the contents so they sit directly under `data/raw/`:

```bash
mv data/raw/physionet.org/files/vindr-spinexr/1.0.0/* data/raw/
rm -rf data/raw/physionet.org
```

Expected layout after move:

```
data/raw/
├── annotations/
├── train_images/
├── test_images/
├── LICENSE.txt
├── SHA256SUMS.txt
└── supplemental_file_DICOM_tags_SpineXR.pdf
```

## Download — AWS S3 (faster)

PhysioNet mirrors credentialed datasets to S3. Request access keys from your PhysioNet profile, then:

```bash
aws s3 sync --no-sign-request \
  s3://physionet-open/vindr-spinexr/1.0.0/ data/raw/
```

(Replace the bucket command according to the instructions on the PhysioNet download page — it changes occasionally.)

## Verify integrity

Never skip this step. A partial download will silently break the pipeline downstream.

```bash
python scripts/verify_checksums.py
```

Runs SHA-256 over every file listed in `data/raw/SHA256SUMS.txt`. Expect ~several minutes for the full 37 GB. Exit code 0 = all match.

For a quick smoke test without hashing 10k DICOMs:

```bash
python scripts/verify_checksums.py --fast
```

## Dataset version

This project pins **VinDr-SpineXR v1.0.0** (the only published version at the time of writing). The version is documented in [../data/README.md](../data/README.md); if PhysioNet releases a new version, update that README and re-run `verify_checksums.py` against the new `SHA256SUMS.txt`.

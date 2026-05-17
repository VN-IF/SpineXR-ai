# SpineXR Class Taxonomy

## Where the class list lives

[`configs/classes.yaml`](../configs/classes.yaml) is the single source of truth for the 7 lesion classes. Three downstream artifacts must stay in sync with it:

| Artifact | Why it duplicates the list | How drift is caught |
|---|---|---|
| `configs/data.yaml` `names:` | YOLOv8 reads it directly during training | `tests/test_classes_config.py::TestClassesYamlVsDataYaml` |
| `src/spinexr/constants.py` `LESION_CLASSES`, `CLASS_NAMES`, `CLASS_NAMES_VN`, `CLASS_NAMES_FR` | Loaded at import-time from `classes.yaml` | `tests/test_classes_config.py::TestClassesYamlVsConstants` |
| `data/interim/annotations_normalized_*.csv` `lesion_type` column | String values, not ids | Validated by `vindr_to_yolo` (returns "unknown lesion class" error if any row's `lesion_type` is outside the known set) |

To add or rename a class: edit `classes.yaml` first, run `make test`, the consistency tests will tell you which other files to update.

## The 7 classes (current — VinDr-SpineXR v1.0.0)

| id | label_en (matches dataset CSV) | label_vn | label_fr |
|---|---|---|---|
| 0 | Osteophytes | Gai xương cột sống | Ostéophytes |
| 1 | Disc space narrowing | Hẹp khoang đĩa đệm | Pincement discal |
| 2 | Foraminal stenosis | Hẹp lỗ liên hợp | Sténose foraminale |
| 3 | Other lesions | Tổn thương khác | Autres lésions |
| 4 | Spondylolysthesis | Trượt đốt sống | Spondylolisthésis |
| 5 | Surgical implant | Dụng cụ phẫu thuật | Matériel chirurgical |
| 6 | Vertebral collapse | Xẹp đốt sống | Tassement vertébral |

"No finding" is **not** a class. Images labeled "No finding" are kept as negative samples (empty label files), which YOLOv8 uses to suppress false positives.

The Vietnamese and French labels are best-effort radiology translations and would benefit from a native-speaker clinician review before clinical demos. Note that id=4 keeps the dataset's "Spondylolysthesis" misspelling in `label_en` for CSV-matching purposes; `label_vn` / `label_fr` use the correct "Spondylolisthésis" form.

## Divergence from ticket AI-04 spec

The original ticket AI-04 listed these 7 classes:

```
disc_degeneration, vertebral_fracture, spondylolisthesis, osteophyte,
disc_space_narrowing, foraminal_stenosis, abnormal_disc_bulge
```

These do **not** match the labels actually present in the VinDr-SpineXR CSVs. We followed the dataset, not the ticket. Here is the reconciliation:

| Ticket spec class | VinDr-SpineXR class | Decision |
|---|---|---|
| `osteophyte` | `Osteophytes` | ✅ Same finding (singular vs plural) |
| `disc_space_narrowing` | `Disc space narrowing` | ✅ Same finding |
| `foraminal_stenosis` | `Foraminal stenosis` | ✅ Same finding |
| `spondylolisthesis` | `Spondylolysthesis` *(dataset typo)* | ✅ Same finding; we keep the dataset spelling so labels match the source CSVs without a rename layer |
| `vertebral_fracture` | `Vertebral collapse` | ⚠️ **Not the same finding.** Vertebral collapse is a specific consequence (loss of vertebral body height) often *caused by* fracture, but radiologically it's not annotated as "fracture" in VinDr-SpineXR. We kept "Vertebral collapse" because that's what the bboxes actually mark. |
| `disc_degeneration` | — | ❌ Not labeled in VinDr-SpineXR. There are no bboxes for this finding in the source CSVs. |
| `abnormal_disc_bulge` | — | ❌ Not labeled in VinDr-SpineXR. |
| — | `Other lesions` | ➕ Catch-all category in VinDr-SpineXR, no analogue in the ticket spec. We keep it because it carries real bboxes (~7% of train annotations) — dropping it would silently discard supervision signal. |
| — | `Surgical implant` | ➕ Post-surgical hardware visible on X-ray. Kept for the same reason. |

**Why we did not rename / remap to the ticket spec:**

1. **Ground truth integrity.** The CSV strings *are* the labels. Inventing a `disc_degeneration` class with zero training samples would inflate `nc=7` in `data.yaml` while producing a model that always predicts probability 0 on it — worse than not having the class at all.
2. **No silent reclassification.** Mapping `Vertebral collapse → vertebral_fracture` would change the clinical meaning of the prediction without changing what the model learns from. A clinician reading the model output would expect "fracture" semantics but get "collapse" predictions.
3. **Scope.** The ticket says "ghi rõ trong README nếu có class nào trong dataset không map được" — this document is that note.

## When the ticket spec wins

If the team eventually wants the AI-04 class taxonomy specifically (e.g., to match a downstream clinical UI or a different evaluation rubric), the next steps would be:

- Acquire a dataset that actually labels `disc_degeneration` and `abnormal_disc_bulge` (VinDr-SpineXR does not), OR train an auxiliary classifier on a different source.
- Decide whether `Vertebral collapse` can be re-labeled as `vertebral_fracture` — this is a clinical call, not a coding one.
- Decide what to do with `Other lesions` (drop / merge / keep as separate).
- Update `classes.yaml` and let the consistency tests guide the rest.

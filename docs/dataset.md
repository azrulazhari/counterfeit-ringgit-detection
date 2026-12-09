# Private reference dataset

The application uses local, processed reference images grouped by denomination, side, split, and authenticity label. Private reference files, standalone sample photos, templates, runtime diagnostics, and OCR logs are excluded from the portfolio. The project author has confirmed permission to share the historical figures already included in the [screenshot gallery](screenshots.md) in this public portfolio. Private reference data and other unpublished assets remain outside that permission. Third-party reuse requires separate authorization.

## Canonical layout

Each group uses the same split and label directories.

~~~text
private-references/
├── RM50_FRONT/
│   ├── train/
│   │   ├── genuine/
│   │   └── counterfeit/
│   └── test/
│       ├── genuine/
│       └── counterfeit/
├── RM50_BACK/     (same split and label layout)
├── RM100_FRONT/   (same split and label layout)
└── RM100_BACK/    (same split and label layout)
~~~

| Canonical | Legacy names accepted |
| --- | --- |
| `RM50_FRONT` | `Rm50_FRONT` |
| `RM50_BACK` | None |
| `RM100_FRONT` | `RM 100_FRONT` |
| `RM100_BACK` | `RM 100_Back`, `RM100_Back` |

The [resolver](../app_paths.py) checks actual group spellings and prefers the canonical directory when both exist. Use the documented capitalization for split and label folders.

## Local provisioning

1. Obtain images you are authorized to use and keep them in a private directory. Set `RINGGIT_DATASET_ROOT` to its absolute path. The default is `dataset_split/` beside the source.
2. Populate `train/genuine/` and `train/counterfeit/` for each group with readable processed PNG files ending in `_p.png`. Automatic routing requires the genuine set for all four groups. Verification requires both classes for the selected group.
3. Populate the `test/` folders for batch or independent evaluation. The GUI does not need a test split.
4. If starting from raw photos, use the staging utilities described in [SETUP.md](../SETUP.md). They write to runtime storage. Review processed images before placing them in the private reference layout. Retain authorized original back photos separately when evaluating OCR.

## Redistribution and split integrity

Record source, ownership, and permitted uses for every reference collection. Before reproducing full or partial Malaysian currency imagery in a public repository, demo, or screenshot, check the applicable conditions and obtain approval where required. Review banknote serials, EXIF metadata, and debug images before sharing any artifact. [Bank Negara Malaysia reproduction guidelines](https://www.bnm.gov.my/media/y3xler52/en_reproduction_guide.pdf)

The historical split contained byte-identical processed counterfeit images in training and test across all four groups. Build fresh splits by physical note. Keep all photos, both sides, crops, and processed variants of each note in one partition. Use hashes to detect exact duplicates and review likely near-duplicates with provenance. Keep reference selection and threshold tuning separate from the held-out evaluation. See [evaluation](evaluation.md).

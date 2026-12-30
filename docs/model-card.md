# Model card

## Intended use

Research comparison of object detectors for four textile-defect classes: `hole`, `stain`, `yarn_missing` and `needle_mark`.

## Models

- YOLO baselines from the pinned Ultralytics release;
- DAC-YOLO: YOLO11n graph surgery with ADown, C2fCIB and CGDF variants;
- FD-YOLO-reimpl and DTM-YOLO-reimpl: independent paper-guided reimplementations extracted from the experiment notebook.

## Limitations

Results depend on the frozen dataset composition, source-domain balance, annotation quality and the exact checkpoint/framework version. The paper-guided implementations are not official author implementations. Cross-domain and second-dataset results must be reported separately from the main v1 test result.

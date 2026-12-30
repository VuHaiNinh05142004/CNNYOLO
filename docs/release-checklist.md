# GitHub release checklist

Before publishing a release:

- [ ] Run `python scripts/validate_repo.py`.
- [ ] Run the graph tests with the pinned `ultralytics==8.4.226` environment.
- [ ] Attach each Kaggle output and run `python scripts/audit_checkpoints.py --root ...`.
- [ ] Confirm every checkpoint's SHA-256 and `run_card.json` match the reported model, seed, data version and config version.
- [ ] Add only small final tables/figures to `results/`; keep raw runs and `.pt` files in external storage.
- [ ] Verify dataset licenses and fill every `license: check` entry in `src/fabric_common/config.py`.
- [ ] Replace the placeholder repository URL in `CITATION.cff`.
- [ ] Review the paper-guided FD/DTM implementation and citations before claiming paper-level reproduction.
- [ ] Create a GitHub release only after the provenance audit has no unresolved checkpoint rows.

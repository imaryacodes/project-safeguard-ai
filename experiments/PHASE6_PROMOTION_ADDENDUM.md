# Phase 6 Promotion Addendum

Promotion completed 2026-12-31 UTC after explicit approval for the candidate at threshold 0.50.

## Artifact and provenance

- Candidate: `mnb_a0.2_charwb_3_5`
- Configuration: `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000)` + `MultinomialNB(alpha=0.2)`
- Fit data: fixed stratified training split only, 4,125 messages (3,611 ham / 514 spam)
- Normalized train/holdout overlap: 0
- Production decision threshold: 0.50, standard pipeline `predict()` behavior
- Artifact: `models/spam_classifier.joblib`, 1,324,321 bytes
- Artifact SHA-256: `bfdbda395f481ec19b37c33d2f6f8a12ae03e306af998daeb4870a03dea8fa8f`
- Metadata SHA-256 (final recorded run): `4e0cf4f67e4f6cb51d03dbaa79ac2fd21468e66217eff2ca6e704ff27e87fe46`
- Version: `safeguard-sms-charwb-mnb-v1`

Reproduction was run twice using `python train_model.py --force`. Both training-only runs produced the same model SHA-256. No holdout predictions were computed during either promotion run.

## Recoverable baseline

The archive was verified before promotion and still matches the pre-promotion artifact and metadata:

- Baseline model SHA-256: `523195cd2811dd3b100e558be4e6a633bfce08219c0fe3de3c00bb65941bc001`
- Baseline metadata SHA-256: `aa62d99851393d244c6c2b96f090c5d2d6fe52827d5eaf0443c56b560939a152`
- Files: `models/archive/baseline_v1_mnb_word_a1.0/`

## Existing frozen evaluation (not rerun)

The candidate's previously recorded one-time holdout result at 0.50 remains: accuracy 98.64%, spam precision 95.97%, spam recall 92.97%, spam F1 94.44%, FNR 7.03%, confusion matrix `[[899, 5], [9, 119]]`. The holdout was not used to tune or promote a different threshold.

## Verification performed

- `python evaluate_model.py`: artifact SHA, pipeline identity, selected config, threshold, and synthetic spam/ham smoke messages verified. It does not evaluate holdout data.
- `python -m unittest discover -s tests -t . -v`: 27 tests passed after promotion.
- API startup loaded the promoted pipeline with metadata integrity verified.
- Repeated training-only promotion yielded the same artifact SHA-256.

# Bahnar → Vietnamese S2TT (RQ1 and RQ2)

Master's thesis workspace on `cuong06/Bahnar_Vietnamese`:

- **RQ1** (Notebooks 01–06): compare **cascaded ASR + MT (C0)** with **direct speech-to-text translation (D0)** on the same frozen test.
- **RQ2** (Notebooks 07–14): with D0 as the starting model and a fixed 20-hour budget of pseudo-labeled VOV4 audio, compare quality-ranked selection (D-Quality) with random selection (D-Random).

The citizen-assistance chatbot lives outside this folder. It uses only the C0 inference API in `src/c0_speech` (see `C0_SPEECH_API.md`).

## Layout

```text
bahnar-s2tt-thesis/
├── notebooks/          # 01–06 RQ1, 07–14 RQ2
├── src/                # ASR / MT / Direct helpers
├── configs/            # asr.yaml, mt.yaml, direct.yaml
├── tests/
├── data/manifests/     # locked RQ1 splits from Notebook 01
├── data/audit/
├── artifacts/          # exported bundles (not required to clone)
└── requirements.txt
```

## Notebooks

| # | File | What it does |
|---|------|----------------|
| 01 | `notebooks/01_data_audit_and_split.ipynb` | Audit HF rows, lock `recording_group_id` splits, write `rq1_*.csv` |
| 02 | `notebooks/02_asr_data_preflight_and_smoke_test.ipynb` | Audio/PCM preflight before full ASR |
| 03 | `notebooks/03_asr_baseline_training.ipynb` | Cascaded ASR: XLS-R-300m CTC, Bahnar speech → Bahnar text |
| 04 | `notebooks/04_mt_baseline_training.ipynb` | Cascaded MT: BARTpho-syllable, Bahnar text → Vietnamese |
| 05 | `notebooks/05_train_direct_s2tt.ipynb` | Direct D0: XLS-R-300m encoder + mBART-50-mmt `vi_VN` decoder |
| 06 | `notebooks/06_rq1_evaluation.ipynb` | Final C0 vs D0 on frozen test (`verify → unlock_test → run_cascaded → run_direct → finalize`) |
| 07 | `notebooks/07_RQ2_VOV4_Discovery.ipynb` | List public Bahnar articles on VOV4 and save their metadata |
| 08 | `notebooks/08_RQ2_VOV4_Media_Probe.ipynb` | Record media URLs already present in the public article HTML (no download) |
| 09 | `notebooks/09_RQ2_VOV4_Pilot_Download_Audio_QA.ipynb` | Pilot download of public audio and technical QA |
| 10 | `notebooks/10_RQ2_VOV4_Full_Expansion_Source_Eligibility.ipynb` | Full source pool and source-level eligibility |
| 11 | `notebooks/11_RQ2_UReal_Segmentation_Dedup_Freeze_UClean.ipynb` | Segment, deduplicate, exclude protected audio, freeze `U_clean` |
| 12 | `notebooks/12_RQ2_PseudoLabel_Quality_Freeze_UPrime.ipynb` | C0 teacher pseudo-labels, quality score calibrated on validation, freeze `U′` |
| 13 | `notebooks/13_RQ2_SameBudget_Selection_Freeze.ipynb` | Freeze the D-Random and D-Quality subsets under the same audio budget |
| 14 | `notebooks/14_RQ2_Final_Train_Evaluate.ipynb` | Continue D0 on each subset, evaluate D0, D-Random and D-Quality on the frozen test |

Matched D0 speech UIDs follow the NB03 eligible set (currently **102,486** train / **11,112** validation). D0 joins only locked Vietnamese targets from RQ1 manifests; Bahnar text is not a Direct model input.

## Environment

Do **not** install into a shared Anaconda/base env.

```bash
cd bahnar-s2tt-thesis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name=bahnar-s2tt --display-name="Python (bahnar-s2tt)"
```

Pinned training runtime (Notebook 03/04/05/06):

- `torch==2.8.0`
- `transformers==4.57.6`
- `accelerate==1.10.1`

In Jupyter: **Select Kernel → Python (bahnar-s2tt)**. Static check without running notebooks:

```bash
python -m pytest -q
```

## How to run stages

Every full notebook uses `FULL_STAGE` in order. Do not jump to `train`.

```text
prepare → pilot → resume_test_a → restart kernel → resume_test_b → train → evaluate
```

- Keep `ALLOW_FULL_TRAINING=False` until `FULL_STAGE="train"`.
- Set `BAHNAR_DURABLE_CHECKPOINT_BUDGET_BYTES` before `resume_test_*` / `train` (no notebook default).
- Default RunPod paths: local `/tmp/bahnar-runtime`, durable `/workspace/bahnar-s2tt-thesis`.
- `HF_HUB_ENABLE_HF_TRANSFER=0`.

### Notebook 05 extra gate (before prepare)

`configs/direct.yaml` `nb03` pins must be filled from the **real** NB03 eligible CSVs:

- `train_eligible_uid_set_hash`
- `validation_eligible_uid_set_hash`
- `train_eligible_file_sha256`
- `validation_eligible_file_sha256`

Empty pins fail closed and print the hashes computed from the current CSVs. Paste those four values, restart the kernel (YAML changes the source fingerprint), then prepare again. Do not invent hashes. Changing YAML after a prepare invalidates the training contract.

Locked Direct models:

- Encoder `facebook/wav2vec2-xls-r-300m` @ `1a640f32ac3e39899438a2931f9924c02f080a54`
- Decoder `facebook/mbart-large-50-many-to-many-mmt` @ `1fc5c3d1fc340141fe0daf7b9898d85c4e60b436`, `target_lang=vi_VN`
- `MAX_AUDIO_DURATION = 40`

Local checkpoint peak is `save_total_limit + 1` (default 3). Durable peak is 4.

## Start here

1. Open Notebook 01 with kernel `bahnar-s2tt`.
2. Keep `GROUP_REVIEW_APPROVED=False` on the first audit pass.
3. Review `data/audit/`, then approve the split.
4. Continue 02 → 03 → 04, then 05 on RunPod after NB03 eligible CSVs exist.
5. Notebook 06 opens only after NB03/NB04/NB05 all have durable best + evaluate success (`SUCCESS_*_EVALUATE`) and frozen-test clean. Stages: `verify → unlock_test → run_cascaded → run_direct → finalize`. Fill exact `ASR_STATE_DIR` / `MT_STATE_DIR` / `DIRECT_STATE_DIR` in the operator-control cell (no auto-latest).
6. RQ2 runs 07 → 14 in order. Each notebook reads the frozen output of the one before it.

## Results and evidence

Final results are reported in the thesis. The sealed evidence bundle `THESIS_EVIDENCE_2026-11-15` (the research archive cited in the thesis) is kept outside this repository. Verify it with `shasum -a 256 -c SHA256SUMS`, then check each inner archive as its `README.md` describes.

Model weights and raw audio, including VOV4 recordings, are not included in this repository's files or in the evidence bundle.

# Obtaining CICIDS2017

## Official source

Use the **Canadian Institute for Cybersecurity (CIC), University of New Brunswick** dataset page:

https://www.unb.ca/cic/datasets/ids-2017.html

This is the authoritative dataset source. It describes the 2017 five-day traffic capture and offers labelled flow CSV data and packet captures. Download the **machine-learning CSV / labelled flow CSV** package from the download links currently provided on that page. Raw PCAPs are not necessary for the thesis workflow based on pre-extracted flow features. Follow the provider's current access and use terms.

## Procedure

1. Open the official dataset page and locate its download section.
2. Download the labelled machine-learning CSV files, commonly distributed as `MachineLearningCSV.zip` (verify the current archive name on the official page).
3. Extract the archive into a local `dataset/raw/` folder, keeping original filenames and an untouched copy of the downloaded files.
4. Confirm the following eight CSV files are present (they may be nested inside an extracted directory):

```text
Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
Friday-WorkingHours-Morning.pcap_ISCX.csv
Monday-WorkingHours.pcap_ISCX.csv
Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
Tuesday-WorkingHours.pcap_ISCX.csv
Wednesday-workingHours.pcap_ISCX.csv
```

5. Keep raw data out of the public code repository. If available, record checksums of the downloaded archives and the extraction date for reproducibility.
6. Run the separately supplied data audit, feature-label conflict quarantine, group-aware partitioning, and training-only preprocessing scripts. **The four appendix scripts alone do not generate the required `.npy` inputs.**

## Thesis preparation summary (reported, not independently reproduced here)

- Initial audit: 2,830,743 records from eight CSV files.
- Conflicting feature-label quarantine: 7,020 records across 698 groups.
- Candidate data: 2,823,723 records, 15 classes.
- Outer split: group-aware 70% train, 15% validation, 15% test, fixed split seed 42.
- Final predictor matrix: 67 numerical features.
- Training-only median imputation and `StandardScaler`; preserve feature groups across partitions.

**Do not** randomly split individual rows or fit imputation/scaling on the entire dataset: that would not reproduce the thesis protocol.

## Attribution

Canadian Institute for Cybersecurity, University of New Brunswick. *Intrusion Detection Evaluation Dataset (CICIDS2017)*: https://www.unb.ca/cic/datasets/ids-2017.html

Dataset paper: Sharafaldin, I., Habibi Lashkari, A., and Ghorbani, A. A. (2018), *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*, Proceedings of ICISSP, pp. 108–116, DOI: https://doi.org/10.5220/0006639801080116

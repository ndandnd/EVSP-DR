# Release review

Only this new directory is a staging candidate. The frozen curve3 source and original Figure 15 files were not edited. Nothing was staged, committed or pushed during preparation.

The scripts accept private input directories at runtime. Their bundled outputs contain aggregate numbers or `Case 01`–`Case 09`; the frontier companion uses separate aliases A/B. No alias-to-source mapping is included. Public output code omits input paths, input hashes, plan identities, source-origin lists, raw rows and per-schedule results. The tie-pilot summary contains counts and interval-width aggregates only, with its secondary-no-replay limitation explicit.

Review checks cover actual private case names and plan IDs, machine/user paths, credential markers, JSON/CSV fields, PDF text/metadata and PNG metadata. Package checksums in `FILES.json` identify only the files offered for release; they are not private input fingerprints. Native run receipts, logs, copied inputs, source manifests and private implementation notes are excluded. The privacy review is recorded in `privacy_check.json` without the private tokens used for checking.

The image/PDF extensions may be ignored by repository rules. `FILE_CANDIDATES.txt` lists them explicitly for the reviewer's deliberate staging decision; no force-add was performed here. Scientific interpretation and release approval remain with the reviewer.

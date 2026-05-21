# Factory Doctor — Vibration Fault Diagnosis

5-fold ensemble pipeline (**0.96857 OOF Macro-F1**) for diagnosing rotating machinery faults (`healthy`, `imbalance`, `misalignment`, `bearing_fault`, `looseness`) from 2,048 Hz accelerometer signals.

## Development & Experiment Log
- `2026-05-01` (step 002): Confirmed identical machine_type and sensor_mount distributions.
- `2026-05-02` (step 003): Observed elevated bearing_fault temperature_c (~49.1 C).
- `2026-05-02` (step 004): Imbalance shows sine-like kurtosis (~-1.39); bearing_fault shows high crest (~3.55).
- `2026-05-03` (step 006): Reduced spectral leakage around non-integer shaft frequencies.
- `2026-05-03` (step 007): Handled +/-0.5% RPM uncertainty across 1X-10X harmonics.
- `2026-05-04` (step 008): Tracked 0.5X, 1.5X, 2.5X, 3.5X, 4.5X looseness indicators.
- `2026-05-04` (step 009): Captured lopsided clipping in looseness signals.
- `2026-05-04` (step 010): Isolated high-frequency bearing ringing for envelope FFT.
- `2026-05-05` (step 012): Computed BPFO, BPFI (+/-1X sidebands), 2xBSF, and FTF peaks/SNRs.
- `2026-05-06` (step 013): Normalized vibration amplitudes within (machine_type, sensor_mount) groups.
- `2026-05-06` (step 014): Achieved 0.96593 5-fold OOF Macro-F1 with l2_regularization=3.0.
- `2026-05-06` (step 015): Achieved 0.96702 5-fold OOF Macro-F1 with reg_lambda=5.0.
- `2026-05-07` (step 016): Resampled FFT and envelope spectra to 0.2X-11.0X grid.
- `2026-05-08` (step 018): 0.55 XGB + 0.15 HGB + 0.30 NN reached 0.96752 OOF Macro-F1.
- `2026-05-08` (step 019): Boosted OOF Macro-F1 from 0.96752 to 0.96857.
- `2026-05-08` (step 020): Added /api/summary, /api/machines, and /api/machine/{idx}.
- `2026-05-09` (step 021): Rendered 1X/2X/3X and BPFO/BPFI/2xBSF markers in canvas charts.
- `2026-05-09` (step 022): Verified 10,000 rows, zero NaNs, and exact sample_submission ID order.
- `2026-05-10` (step 023): Verified 2,048 Hz sampling rate and 5 fault classes.
- `2026-05-10` (step 024): Confirmed identical machine_type and sensor_mount distributions.
- `2026-05-11` (step 026): Imbalance shows sine-like kurtosis (~-1.39); bearing_fault shows high crest (~3.55).
- `2026-05-11` (step 027): Added proximity features for 1X/2X/3X near 50 Hz and 100 Hz.
- `2026-05-11` (step 028): Reduced spectral leakage around non-integer shaft frequencies.
- `2026-05-12` (step 029): Handled +/-0.5% RPM uncertainty across 1X-10X harmonics.
- `2026-05-12` (step 030): Tracked 0.5X, 1.5X, 2.5X, 3.5X, 4.5X looseness indicators.
- `2026-05-13` (step 031): Captured lopsided clipping in looseness signals.
- `2026-05-13` (step 032): Isolated high-frequency bearing ringing for envelope FFT.
- `2026-05-13` (step 033): Separated repeating bearing knocks from isolated process knocks.
- `2026-05-14` (step 034): Computed BPFO, BPFI (+/-1X sidebands), 2xBSF, and FTF peaks/SNRs.
- `2026-05-14` (step 035): Normalized vibration amplitudes within (machine_type, sensor_mount) groups.
- `2026-05-15` (step 037): Achieved 0.96702 5-fold OOF Macro-F1 with reg_lambda=5.0.
- `2026-05-15` (step 038): Resampled FFT and envelope spectra to 0.2X-11.0X grid.
- `2026-05-16` (step 039): OrderTabNet reached 0.96256 5-fold OOF Macro-F1.
- `2026-05-16` (step 040): 0.55 XGB + 0.15 HGB + 0.30 NN reached 0.96752 OOF Macro-F1.
- `2026-05-17` (step 041): Boosted OOF Macro-F1 from 0.96752 to 0.96857.
- `2026-05-17` (step 042): Added /api/summary, /api/machines, and /api/machine/{idx}.
- `2026-05-18` (step 044): Verified 10,000 rows, zero NaNs, and exact sample_submission ID order.
- `2026-05-18` (step 045): Verified 2,048 Hz sampling rate and 5 fault classes.
- `2026-05-19` (step 046): Confirmed identical machine_type and sensor_mount distributions.
- `2026-05-19` (step 047): Observed elevated bearing_fault temperature_c (~49.1 C).
- `2026-05-19` (step 048): Imbalance shows sine-like kurtosis (~-1.39); bearing_fault shows high crest (~3.55).
- `2026-05-20` (step 049): Added proximity features for 1X/2X/3X near 50 Hz and 100 Hz.
- `2026-05-20` (step 050): Reduced spectral leakage around non-integer shaft frequencies.
- `2026-05-21` (step 051): Handled +/-0.5% RPM uncertainty across 1X-10X harmonics.
- `2026-05-21` (step 052): Tracked 0.5X, 1.5X, 2.5X, 3.5X, 4.5X looseness indicators.

# Paired multibeam temperature simulations

This patch is for the December 22 laptop snapshot, with its existing Planck YAML. It includes the relevant v3 code. Do not apply the v3 patch first. The new entry point leaves main_sims.py in place. The shared helpers now support unlensed CAMB files, explicit fixed cosmologies, correct multipole alignment for BasicCMB, capped split sizes and a length check on the noise model.

## Before a large run

The multibeam config selects unlensed TT, a zero-width target and unfiltered noise. It inherits the laptop Planck uniform half-widths (10, 10, 5, 10, 10, 200) in parameter order (ombh2, omch2, tau, As, ns, cosmomc_theta). The four fixed peak probes come from v3's narrower distribution. They lie inside the laptop bounds, but their previous percentile labels do not carry over. To select candidates again, run the following and inspect candidates.csv and probes.yaml before replacing cmbml/cfg/splits/multibeam_probes.yaml. This is optional for testing the pipeline.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python select_fixed_skies.py --workers 4 --count 512 --output peak_candidates_v4

The seven tests share 200 sets of stochastic inputs. The four peak probes use indices 0 through 99. Train and Valid have their own draws. The fixed templates and noise model are common across populations. The dataset's pairing.csv is a design record, not proof of completion. Treat each index as one paired group in cross-split comparisons.

## Check the installation

Use the cmb-ml environment from the repository root. Set CMB_ML_DATA to your data root for asset-backed runs. Keep the current Planck YAML and sim_flex_fgs.yaml alongside the patch changes in version control.

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m pytest -q test_multibeam.py
    python main_sims_multibeam.py --cfg job
    OMP_NUM_THREADS=4 python check_foreground_projection.py

The last check uses synthetic fields at sky NSIDE 2048, output NSIDE 512, and lmax 1280. It is independent of the mission assets. A longer optional CAMB check of all 1,000 test cases is available via check_crn_theory.py --workers 4.

## Real-data smoke run

Use a fresh dataset name. Existing output files can be overwritten. This example runs one Train, one Valid, two of each main test and one of each peak probe. It needs both detector tables, Planck HFI RIMO, variance maps, the usual noise model and PySM templates. The default noise setup uses the project's downloader. If the noise caches and noise model are already installed for this dataset, set stages.noise_setup=false.

    export OMP_NUM_THREADS=8
    export OPENBLAS_NUM_THREADS=1
    python main_sims_multibeam.py dataset_name=CRN_v4_smoke \
      splits.Train.n_sims=1 splits.Valid.n_sims=1 splits.TestVT.n_sims=2 \
      splits.TestFP.n_sims=2 splits.TestFW.n_sims=2 splits.TestFLeft.n_sims=1 \
      splits.TestFRight.n_sims=1 splits.TestFLow.n_sims=1 splits.TestFHigh.n_sims=1
    python check_multibeam_output.py "$CMB_ML_DATA/Datasets/CRN_v4_smoke" --index 0
    python check_multibeam_output.py "$CMB_ML_DATA/Datasets/CRN_v4_smoke" --index 1

Expect 144 and 48 channel maps respectively. The checker validates the CMB coefficients against the saved theory and z, independently synthesizes each component and compares their pixel sum plus noise with the saved observations. It reads Planck and CMBML widths from FITS headers. It does not independently establish the calibration or scientific realism of the templates. Use this checker in place of the v3 notebook's saved-data section, which expects combined foreground files.

## Stage switches and cache layout

All stages default to true. Disable stages whose outputs are already available. Always use a new dataset for changed physical inputs. Matching filenames alone do not verify cache compatibility.

| Switch | Product |
|---|---|
| theory | Parameter draws and CAMB spectra, one spectrum per fixed split |
| noise_setup | Noise scale maps and model download |
| noise | One unfiltered noise map per pool, index and frequency |
| fg_configs | Parameters including seeds for varied foregrounds |
| fixed_fg | One fixed alm array per channel, integrated over the RIMO bandpass |
| varied_fg | One summed dust and synchrotron alm array per pool, index and channel |
| standardized_cmb | One dimensionless Gaussian z array per pool and index |
| alms | Unbeamed CMB coefficients scaled by sqrt(C_ell) per split and index, and pairing.csv |
| render | Target and observation FITS files for each requested beam |

Under Simulation_Working/Simulation_D_Alms, the paths are Fixed/fg_100_alm.npy, SharedTest/sim0000/varied_fg_100_alm.npy, SharedTest/sim0000/z_alm.npy and TestFP/sim0000/cmb_alm.npy, for example. For training and validation use Train and Valid as both pool and split. All arrays use healpy packed complex128 order. Physical coefficients are in microkelvin CMB. No per-realization power normalization is applied. Noise is in Simulation_Working/Simulation_E_Noise.

Fixed and varied intensities are computed separately at NSIDE 2048 in MJy/sr. Both use the existing effective-frequency unit conversion. For the varied sky, the same realization feeds all four channels. The default evaluates dust and synchrotron at each effective center. For a matched bandpass sensitivity run in a separate dataset set model.sim.do_bandpass_int_each_sim=true. The integration test with a local CO template verifies line inclusion only.

The renderer sums the three signal arrays, applies a common channel beam to the sum, synthesizes at NSIDE 512, and adds the same unfiltered noise once. NoneBeam, Common20p6, Planck and CMBML use unity, a 20.6 arcmin Gaussian and per-channel Gaussians from the two detector tables respectively. All retain lmax 1280. The unsmoothed target is identical across branches. No additional pixel window is applied. This handles full-mission Stokes I. The legacy half-mission workflow expects different files.

To rerender only the common beam of the smoke dataset, retain the original split sizes.

    python main_sims_multibeam.py dataset_name=CRN_v4_smoke \
      splits.Train.n_sims=1 splits.Valid.n_sims=1 splits.TestVT.n_sims=2 \
      splits.TestFP.n_sims=2 splits.TestFW.n_sims=2 splits.TestFLeft.n_sims=1 \
      splits.TestFRight.n_sims=1 splits.TestFLow.n_sims=1 splits.TestFHigh.n_sims=1 \
      stages.theory=false stages.noise_setup=false stages.noise=false \
      stages.fg_configs=false stages.fixed_fg=false stages.varied_fg=false \
      stages.standardized_cmb=false stages.alms=false 'beams=[Common20p6]'

For production use python main_sims_multibeam.py with a fresh dataset name after reviewing the cosmology settings. Allow roughly 1.3 TiB for default double-precision maps, alms and noise, plus other assets, logs, and downstream preprocessing. For main_map_common_prep.py select --config-name config_sim_multibeam and analysis_beam=Common20p6 or another branch. Downstream method repositories must select the same branch.

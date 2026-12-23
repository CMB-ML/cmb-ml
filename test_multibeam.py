"""Offline integration tests with small local substitutes for external science assets."""
from pathlib import Path
import shutil
import csv
from itertools import combinations

from astropy.io import fits
import healpy as hp
import hydra
import numpy as np
from omegaconf import open_dict
import pytest

from main_sims_multibeam import build_pipeline, FixedForegroundAlmsExecutor
from cmbml.sims.paired import TESTS, unit_alm, apply_theory, pool_name, component_splits
from cmbml.sims.cmb_factory import BasicCMB
from select_fixed_skies import first_peak, choose


def test_ell_alignment_and_seed():
    spectrum = np.zeros((5, 21))
    spectrum[0] = np.arange(21)
    spectrum[1, 7] = 56 / (2*np.pi)
    state = np.random.get_state()
    alm = BasicCMB.draw_alms(spectrum, 14, 20, temperature_only=True)
    np.testing.assert_array_equal(np.random.get_state()[1], state[1])
    np.testing.assert_array_equal(alm, BasicCMB.draw_alms(spectrum[:, 2:], 14, 20, temperature_only=True))
    assert np.flatnonzero(hp.alm2cl(alm)).tolist() == [7]
    assert np.flatnonzero(hp.alm2cl(BasicCMB.draw_alms(spectrum, 14, 20)[0])).tolist() == [7]
    with pytest.raises(ValueError):
        BasicCMB.draw_alms(np.delete(spectrum, 11, axis=1), 14, 20)


def test_probe_selection():
    x = np.arange(350)
    np.testing.assert_allclose(first_peak(5000-(x-221.4)**2), [221.4, 5000.0])
    picks, ranks = choose(np.random.default_rng(11).normal(size=(500, 2)))
    assert len(set(picks.values())) == 4
    assert ranks[picks["TestFLeft"], 0] < .1 and ranks[picks["TestFHigh"], 1] > .9


def config(root, nside=8, lmax=18):
    with hydra.initialize(config_path="cmbml/cfg", version_base=None):
        cfg = hydra.compose(config_name="config_sim_multibeam")
    cfg.local_system.datasets_root = str(root)
    cfg.local_system.assets_dir = str(root / "Assets")
    cfg.dataset_name = "fixture"
    cfg.scenario.use_rimo = cfg.scenario.use_rimo_cen_freq = False
    cfg.nside = nside
    cfg.model.sim.nside_sky = 2*nside
    cfg.model.sim.cmb.ell_max = max(350, lmax)
    cfg.model.sim.downgrade_lmax = lmax
    cfg.model.sim.noise.lmax_avg_map = cfg.model.sim.noise.lmax_out = lmax
    cfg.stages.noise_setup = cfg.stages.fixed_fg = False
    for name in cfg.splits:
        if name.startswith(("Train", "Valid", "Test")):
            cfg.splits[name].n_sims = 3 if name in TESTS[:3] else 2
    return cfg


def test_guards(tmp_path):
    cfg = config(tmp_path)
    assert cfg.splits.TestFP.fixed_params.pivot_scalar == 0.002
    assert cfg.model.sim.cmb.camb_params.pivot_scalar.value == 0.05
    assert cfg.splits.TestFW.fixed_params.H0 == 69.7
    assert cfg.splits.TestFW.ps_fidu_fixed and not cfg.splits.TestFP.ps_fidu_planck
    cfg.model.sim.cmb.do_lensing = True
    with pytest.raises(ValueError):
        build_pipeline(cfg)
    cfg.model.sim.cmb.do_lensing = False
    cfg.model.sim.noise.do_beam_filter = True
    with pytest.raises(ValueError):
        build_pipeline(cfg)


def prepare_fixture(cfg, root):
    # Use an actual local PySM PowerLaw model and toy stationary noise inputs.
    n, lmax = cfg.nside, cfg.model.sim.downgrade_lmax
    asset = root / "Assets"
    (asset / "CMB-ML").mkdir(parents=True)
    (asset / "Planck").mkdir()
    filename = "cmb-ml_deltabandpass.tbl"
    table = asset / "CMB-ML" / filename
    shutil.copy(Path(__file__).parent / "assets" / "CMB-ML" / filename, table)
    widths = table.read_text().replace("43.0 ", " 9.7 ").replace("32.4 ", " 7.3 ")
    widths = widths.replace("22.3 ", " 5.0 ").replace("22.0 ", " 4.9 ")
    (asset / "Planck" / "planck_deltabandpass.tbl").write_text(widths)
    dataset = root / cfg.dataset_name
    work = dataset / "Simulation_Working"
    noise = dataset / "NoiseModel"
    noise.mkdir(parents=True)
    template = root / "powerlaw.fits"
    fg = np.random.default_rng(56).normal(50, 8, hp.nside2npix(2*n))
    hp.write_map(template, fg, column_units=["uK_RJ"], dtype=np.float64)
    with open_dict(cfg.model.sim):
        cfg.model.sim.fgs = {"local": {
            "class": "PowerLaw", "map_I": str(template), "freq_ref_I": "30 GHz",
            "has_polarization": False, "map_pl_index": -3.,
            "dist": {"pl_index": {"draw": "Uniform", "low": -3.2, "high": -2.8}}}}
    for freq in cfg.detectors:
        np.savez(noise / f"noise_model_{freq}_100.npz", maps_unit="uK_CMB",
                 components=np.zeros((1, lmax+1)), mean_ps=np.full(lmax+1, -3.), variance=[1.])
        for fn, data, units in [
            (noise / f"avg_{freq}_I_100.fits", np.zeros(hp.nside2npix(n)), "uK_CMB"),
            (work / "Simulation_B_NoiseCache" / f"{freq}_noise_sd_map.fits",
             np.ones(hp.nside2npix(n)), "uK_CMB")]:
            fn.parent.mkdir(parents=True, exist_ok=True)
            hp.write_map(fn, data, column_units=[units], dtype=np.float64)
        fixed = work / "Simulation_D_Alms/Fixed"
        fixed.mkdir(exist_ok=True, parents=True)
        np.save(fixed / f"fg_{freq}_alm.npy", hp.map2alm(np.full_like(fg, 3.), lmax=lmax, pol=False))


def test_end_to_end(tmp_path):
    cfg = config(tmp_path)
    prepare_fixture(cfg, tmp_path)
    pipeline = build_pipeline(cfg)
    pipeline.prerun_pipeline()
    pipeline.run_pipeline()
    dataset = tmp_path / cfg.dataset_name
    work = dataset / "Simulation_Working"
    ps = work / "Simulation_CMB_Power_Spectra"
    a = np.loadtxt(ps / "TestFW/cmb_ps_fid.txt")
    b = np.loadtxt(ps / "TestFP/cmb_ps_fid.txt")
    assert not np.allclose(a[:,1], b[:,1]) and np.all(a[:,5:] == 0)
    assert not (ps / "TestFW/sim0000/cmb_ps_fid.txt").exists()
    for name in ("Train", "Valid", *TESTS):
        verify_maps(cfg, dataset, name)
    check_pairs(cfg, dataset)
    from check_multibeam_output import check
    assert check(dataset) == 144
    # Rendering alone, without access to the original foreground templates.
    (tmp_path / "powerlaw.fits").unlink()
    for stage in cfg.stages:
        cfg.stages[stage] = stage == "render"
    cfg.beams = ["Planck"]
    path = dataset / "Simulation_Planck/TestFW/sim0001/obs_100_map.fits"
    old = hp.read_map(path)
    path.unlink()
    build_pipeline(cfg).run_pipeline()
    np.testing.assert_array_equal(old, hp.read_map(path))


def verify_maps(cfg, dataset, split):
    work = dataset / "Simulation_Working"
    alms = work / "Simulation_D_Alms" / split
    pool = pool_name(split)
    shared = work / "Simulation_D_Alms" / pool
    noises = work / "Simulation_E_Noise" / pool
    n = max(cfg.splits[s].n_sims for s in TESTS) if split in TESTS else cfg.splits[split].n_sims
    assert len(list(shared.rglob("varied_fg_*npy"))) == len(cfg.detectors)*n
    assert len(list(noises.rglob("noise_*fits"))) == len(cfg.detectors)*n
    cmb = np.load(alms / "sim0000/cmb_alm.npy")
    assert not np.array_equal(cmb, np.load(alms / "sim0001/cmb_alm.npy"))
    assert not np.array_equal(np.load(shared/"sim0000/varied_fg_100_alm.npy"), np.load(shared/"sim0001/varied_fg_100_alm.npy"))
    assert not np.array_equal(hp.read_map(noises/"sim0000/noise_100_map.fits"),
                              hp.read_map(noises/"sim0001/noise_100_map.fits"))
    for beam, widths in zip(cfg.beams, [[0]*4, [20.6]*4, [9.7,7.3,5,4.9], [43,32.4,22.3,22]]):
        folder = dataset / f"Simulation_{beam}" / split / "sim0000"
        np.testing.assert_allclose(hp.read_map(folder / "cmb_map_fid.fits"),
                                   hp.alm2map(cmb, cfg.nside, pol=False), atol=1e-10)
        for freq, width in zip(cfg.detectors, widths):
            sub = "sim0000"
            fg = np.load(shared / sub / f"varied_fg_{freq}_alm.npy")
            fg += np.load(work / "Simulation_D_Alms/Fixed" / f"fg_{freq}_alm.npy")
            noise = hp.read_map(noises / sub / f"noise_{freq}_map.fits")
            assert np.std(noise) > 0
            path = folder / f"obs_{freq}_map.fits"
            header = fits.getheader(path, 1)
            assert header["FWHMAM"] == width and header["SPLIT"] == split
            assert header["PAIRID"] == f"{pool}/sim0000"
            for key, label in [("ZID","z"), ("FGID","fg"), ("NOISEID","noise")]:
                assert header[key] == f"{pool}/sim0000/{label}"
            ell, _ = hp.Alm.getlm(cfg.model.sim.downgrade_lmax)
            sigma = np.deg2rad(width/60)/np.sqrt(8*np.log(2))
            expected = (cmb + fg)*np.exp(-.5*ell*(ell+1)*sigma**2)
            np.testing.assert_allclose(hp.read_map(path)-noise,
                                       hp.alm2map(expected, cfg.nside, pol=False), atol=1e-9)


def test_band_rms():
    from audit_temperature_seeds import band_rms
    a = np.zeros(hp.Alm.getsize(12), complex)
    a[7] = np.sqrt(4*np.pi)
    assert np.isclose(band_rms(a, np.ones(13), 2, 7), 1.)
    assert np.isclose(band_rms(a, np.ones(13)*.5, 2, 7), .5)
    assert band_rms(a, np.ones(13), 8, 12) == 0


def test_roster_and_prep(tmp_path):
    with hydra.initialize(config_path="cmbml/cfg", version_base=None):
        cfg = hydra.compose(config_name="config_sim_multibeam", overrides=["analysis_beam=Planck"])
    cfg.local_system.datasets_root = str(tmp_path)
    cfg.local_system.assets_dir = str(tmp_path)
    assert "TestFFN" not in cfg.splits
    assert sum(v.n_sims for k,v in cfg.splits.items_ex(resolve=False)
               if k.startswith(("Train", "Test", "Valid"))) == 2250
    assert cfg.pipeline.make_sims.dir_name == "Simulation_Planck"
    assert "Planck" in cfg.pipeline.data_preprocess.dir_name
    assert "Planck" in cfg.pipeline.get_data_stats.dir_name
    build_pipeline(cfg)


def test_probes_within_distribution():
    with hydra.initialize(config_path="cmbml/cfg", version_base=None):
        cfg = hydra.compose(config_name="config_sim_multibeam")
    for name in ("TestFLeft", "TestFRight", "TestFHigh", "TestFLow"):
        split = cfg.splits[name]
        assert split.n_sims == 100 and split.ps_fidu_fixed
        for param, spec in cfg.model.sim.cmb.camb_params.items():
            value = split.fixed_params[param]
            if "value" in spec:
                assert value == spec.value
            else:
                assert abs(value - spec.mean) <= spec.sigma_fac * spec.std


def test_truncated_noise():
    from cmbml.sims.physics_instrument.noise_correlated import NoiseCorrelatedCore
    import pysm3.units as u
    core = NoiseCorrelatedCore(8, 18, "I")
    model = dict(mean_ps=np.zeros(9), variance=np.ones(1), components=np.ones((1,9)),
                 maps_unit="uK_CMB")
    with pytest.raises(ValueError, match="Noise model ends"):
        core.get_noise_map(55, model, np.ones(hp.nside2npix(8))*u.uK_CMB, None)


def check_pairs(cfg, dataset):
    work = dataset / "Simulation_Working"
    base = work / "Simulation_D_Alms"
    theory = work / "Simulation_CMB_Power_Spectra"
    n = cfg.splits.TestVT.n_sims
    rows = list(csv.DictReader((dataset / "pairing.csv").open()))
    assert len(rows) == sum(cfg.splits[s].n_sims for s in ("Train", "Valid", *TESTS))
    assert len(list((base/"SharedTest").rglob("z_alm.npy"))) == n
    assert len(list((work/"Simulation_C_Configs"/"SharedTest").rglob("fg_params.yaml"))) == n
    for s in TESTS:
        assert not list((base/s).rglob("varied_fg_*.npy"))
        assert not (work/"Simulation_E_Noise"/s).exists()
    for i in range(n):
        sim = f"sim{i:04}"
        group = [r for r in rows if r["sim"] == sim and r["split"] in TESTS]
        assert {r["split"] for r in group} == {s for s in TESTS if i < cfg.splits[s].n_sims}
        for key in ("pair_id", "fg_id", "noise_id", "z_id", "z_seed", "noise_seed_100"):
            assert len({r[key] for r in group}) == 1
        z = np.load(base/"SharedTest"/sim/"z_alm.npy")
        np.testing.assert_array_equal(z, unit_alm(int(group[0]["z_seed"]), cfg.model.sim.downgrade_lmax))
        lmax = hp.Alm.getlmax(z.size)
        ls = np.arange(2, lmax+1)
        power, model = {}, {}
        for r in group:
            s = r["split"]
            a = np.load(base/s/sim/"cmb_alm.npy")
            path = theory/s/sim if s == "TestVT" else theory/s
            dl = np.loadtxt(path/"cmb_ps_fid.txt")[:lmax+1, 1]
            model[s] = dl[2:] * 2*np.pi / (ls*(ls+1))
            power[s] = hp.alm2cl(a)[2:]
            np.testing.assert_allclose(power[s]/model[s], hp.alm2cl(z)[2:], rtol=1e-12, atol=0)
            np.testing.assert_allclose(a, hp.almxfl(z, np.r_[0,0,np.sqrt(model[s])]), rtol=1e-12, atol=0)
        for a, b in combinations(model, 2):
            np.testing.assert_allclose(power[a]/power[b], model[a]/model[b], rtol=1e-12, atol=0)
    for key in ("pair_id", "z_seed", "noise_seed_100"):
        assert len({r[key] for r in rows}) == n + cfg.splits.Train.n_sims + cfg.splits.Valid.n_sims
    for a,b in combinations(("Train", "Valid", "SharedTest"),2):
        for directory, file in [("Simulation_D_Alms", "varied_fg_100_alm.npy"), ("Simulation_E_Noise", "noise_100_map.fits")]:
            assert (work/directory/a/"sim0000"/file).read_bytes() != (work/directory/b/"sim0000"/file).read_bytes()


def test_realization_spectrum_ratio_at_1280():
    ell = np.arange(1281)
    z = unit_alm(18742, 1280)
    assert np.all(z[:1281].imag == 0)
    np.testing.assert_allclose(z[:1281].real.var(), 1, atol=.12)
    np.testing.assert_allclose([z[1281:].real.var(), z[1281:].imag.var()], [.5,.5], atol=.005)
    x = np.where(ell >= 2, (1+.7*np.sin(ell/42))/(1+ell)**2, 0.)
    y = np.where(ell >= 2, (1+.4*np.cos(ell/28))/(1+ell)**2, 0.)
    before = z.copy()
    px, py = (hp.alm2cl(apply_theory(z, cl)) for cl in (x,y))
    np.testing.assert_array_equal(z, before)
    assert np.all(px[:2] == 0) and np.all(py[:2] == 0)
    np.testing.assert_allclose(px[2:]/py[2:], x[2:]/y[2:], rtol=1e-12, atol=0)
    np.testing.assert_allclose(px[2:]/x[2:], hp.alm2cl(z)[2:], rtol=1e-12, atol=0)
    assert np.std(px[2:]/x[2:]) > .01
    other = hp.alm2cl(apply_theory(unit_alm(18743, 1280), y))
    assert not np.allclose(px[2:]/other[2:], x[2:]/y[2:])


def test_pool_intervals():
    from cmbml.core import Split
    from omegaconf import OmegaConf
    def group(name, start, stop):
        return Split(name, OmegaConf.create(dict(n_sims=stop, resume_at=start)))
    pools = component_splits([group("TestFP", 150, 200), group("TestFW", 175, 200),
                              group("TestFHigh", 90, 100), group("Train", 800, 800)])
    assert [i for s in pools for i in s.iter_sims()] == [*range(90,100), *range(150,200)]


def test_paired_bootstrap():
    from cmbml.analysis.paired_bootstrap import paired_bootstrap
    long = {f"SharedTest/sim{i:04}": i for i in range(200)}
    short = {k: long[k]+4 for k in reversed(list(long)[:100])}
    series = dict(left=short, right=long)
    def difference(x):
        return np.mean(x["left"] - x["right"])
    with pytest.raises(ValueError, match="Unmatched"):
        paired_bootstrap(series, difference)
    out = paired_bootstrap(series, difference, n_boot=200, overlap=True, expected_n=100)
    assert out["se"] == 0 and out["lower"] == out["upper"] == out["estimate"] == 4
    assert out["excluded"] == dict(left=0, right=100)
    with pytest.raises(ValueError, match="Unexpected"):
        paired_bootstrap(series, difference, overlap=True, expected_n=200)


def test_production_design_and_index_boundary(tmp_path):
    from cmbml.sims.stage_executors.multibeam import MakeAlmsExecutor
    from cmbml.sims.paired import write_pairing
    with hydra.initialize(config_path="cmbml/cfg", version_base=None):
        cfg = hydra.compose(config_name="config_sim_multibeam", overrides=["+n_infer_cap=200"])
    cfg.local_system.datasets_root = str(tmp_path)
    cfg.local_system.assets_dir = str(tmp_path)
    capped = MakeAlmsExecutor(cfg)
    assert all(capped.splits[s].n_sims == 100 for s in TESTS[3:])
    cfg.n_infer_cap = None
    ex = MakeAlmsExecutor(cfg)
    assert [s.n_sims for s in component_splits(ex.splits)] == [1000,250,200]
    write_pairing(cfg, ex.splits, ex.name_tracker)
    rows = list(csv.DictReader((tmp_path/cfg.dataset_name/"pairing.csv").open()))
    assert len(rows) == 2250
    assert len({r["pair_id"] for r in rows}) == 1450
    for col in ("z_seed", "noise_seed_100", "noise_seed_143", "noise_seed_217", "noise_seed_353"):
        assert len({r[col] for r in rows}) == 1450
    assert {r["split"] for r in rows if r["pair_id"] == "SharedTest/sim0099"} == set(TESTS)
    assert {r["split"] for r in rows if r["pair_id"] == "SharedTest/sim0100"} == set(TESTS[:3])
    assert not any(r["pair_id"] == "SharedTest/sim0200" for r in rows)


def test_fixed_co_bandpass(tmp_path, monkeypatch):
    """Exercise real PySM co1 and the RIMO reader with local surrogate FITS data."""
    import pysm3
    import pysm3.units as u
    from cmbml.sims.foreground_projection import project_intensity
    cfg = config(tmp_path)
    cfg.detectors = [217]
    cfg.model.sim.preset_strings = ["co1"]
    assets = tmp_path / "Assets"
    (assets / "CMB-ML").mkdir(parents=True)
    (assets / "Planck").mkdir()
    name = "cmb-ml_deltabandpass.tbl"
    shutil.copy(Path(__file__).parent / "assets/CMB-ML" / name, assets / "CMB-ML" / name)
    with pytest.raises(ValueError, match="RIMO"):
        FixedForegroundAlmsExecutor(cfg)
    cfg.scenario.use_rimo = cfg.scenario.use_rimo_cen_freq = True
    freqs = np.linspace(185., 255., 401)
    cols = [fits.Column(name="WAVENUMBER", unit="GHz", format="D", array=freqs),
            fits.Column(name="TRANSMISSION", format="D", array=np.exp(-((freqs-217)/17)**2))]
    hdu = fits.BinTableHDU.from_columns(cols, name="BANDPASS_F217")
    hdu.writeto(assets / "Planck/HFI_RIMO_R3.00.fits")
    template = tmp_path / "co.fits"
    nside = cfg.model.sim.nside_sky
    lines = np.zeros((3, hp.nside2npix(nside)))
    lines[1] = np.linspace(0, 1.e-5, lines.shape[1])
    hp.write_map(template, lines, column_units=["K_CMB"]*3, dtype=np.float64)
    monkeypatch.setattr(pysm3.utils.RemoteData, "get", lambda self, name: str(template))
    executor = FixedForegroundAlmsExecutor(cfg)
    executor.execute()
    folder = tmp_path / "fixture/Simulation_Working/Simulation_D_Alms/Fixed"
    integrated = np.load(folder / "fg_217_alm.npy")
    assert np.isfinite(integrated).all() and np.linalg.norm(integrated[1:]) > 0
    det = executor.instrument.dets[217]
    sky = pysm3.Sky(nside=nside, preset_strings=["co1"], output_unit=u.MJy/u.sr)
    center = project_intensity(sky, det, nside, cfg.model.sim.downgrade_lmax, integrate=False)
    np.testing.assert_array_equal(center, np.zeros_like(integrated))


def test_projection():
    from check_foreground_projection import check
    check(nside_sky=32, nside=8, lmax=18)


def test_standardized_only(tmp_path):
    cfg = config(tmp_path)
    for key in cfg.stages:
        cfg.stages[key] = key == "standardized_cmb"
    pipeline = build_pipeline(cfg)
    pipeline.run_pipeline()
    base = tmp_path / "fixture/Simulation_Working/Simulation_D_Alms"
    assert len(list(base.rglob("z_alm.npy"))) == 7
    draws = [np.load(base / key / "sim0000/z_alm.npy") for key in ("Train", "Valid", "SharedTest")]
    for z in draws:
        assert z.dtype == np.complex128 and not z[:19].imag.any()
    assert all(not np.array_equal(a, b) for a, b in combinations(draws, 2))
    pipeline.run_pipeline()
    np.testing.assert_array_equal(draws[2], np.load(base / "SharedTest/sim0000/z_alm.npy"))

import unittest
import numpy as np
from config import SimulationConfig, Config, DEFAULT_CONFIG
import sim_taichi
import common
import filtering
import spot_sim
import masking
import diffusion


class TestSimulationConfig(unittest.TestCase):
    def test_default_config(self):
        cfg = SimulationConfig()
        self.assertTrue(cfg.enable_analog)
        self.assertEqual(cfg.analog_type, 'rgb')
        self.assertEqual(cfg.samples, 1800)
        self.assertEqual(cfg.rgb_bandwidth, 7.0e6)
        self.assertIsNone(cfg.luma_bandwidth)
        self.assertIsNone(cfg.chroma_bandwidth)
        self.assertEqual(cfg.ntsc_filter_type, 'adaptive')
        self.assertEqual(cfg.ntsc_luma_trap_depth, 0.0)
        self.assertEqual(cfg.ntsc_system, 'standard')
        self.assertEqual(cfg.ntsc_frame_count, 0)
        self.assertTrue(cfg.enable_masking)
        self.assertTrue(cfg.enable_diffusion)
        self.assertEqual(cfg.scanline_method, DEFAULT_CONFIG.scanline_method)
        self.assertEqual(cfg.mask_type, 'rgb')
        self.assertEqual(cfg.subpixel_mask_pattern, -1)
        self.assertEqual(cfg.mask_triads, 500.0)
        self.assertEqual(cfg.mask_smoothness, 0.0)
        self.assertEqual(cfg.diffusion_type, 'gaussian')
        self.assertEqual(cfg.output_resolution, (2160, 2880))
        self.assertEqual(cfg.max_spot_size, 0.9)
        self.assertEqual(cfg.min_spot_size, 0.4)
        self.assertEqual(cfg.interlacing_type, 'weave')
        self.assertTrue(cfg.odd_field_first)
        self.assertEqual(cfg.output_gamma, 'srgb')

    def test_custom_config(self):
        cfg = SimulationConfig(
            enable_analog=False,
            analog_type='svideo',
            rgb_bandwidth=3.5e6,
            luma_bandwidth=3.8e6,
            chroma_bandwidth=1.2e6,
            ntsc_filter_type='comb',
            ntsc_luma_trap_depth=16.0,
            ntsc_system='snes',
            ntsc_frame_count=1,
            scanline_method='fast',
            mask_type='subpixel',
            diffusion_type='box',
            output_resolution=(240, 320),
            interlacing_type='bob',
            odd_field_first=False,
            output_gamma='2.4',
        )
        self.assertFalse(cfg.enable_analog)
        self.assertEqual(cfg.analog_type, 'svideo')
        self.assertEqual(cfg.rgb_bandwidth, 3.5e6)
        self.assertEqual(cfg.luma_bandwidth, 3.8e6)
        self.assertEqual(cfg.chroma_bandwidth, 1.2e6)
        self.assertEqual(cfg.ntsc_filter_type, 'comb')
        self.assertEqual(cfg.ntsc_luma_trap_depth, 16.0)
        self.assertEqual(cfg.ntsc_system, 'snes')
        self.assertEqual(cfg.ntsc_frame_count, 1)
        self.assertEqual(cfg.scanline_method, 'fast')
        self.assertEqual(cfg.mask_type, 'subpixel')
        self.assertEqual(cfg.diffusion_type, 'box')
        self.assertEqual(cfg.output_resolution, (240, 320))
        self.assertEqual(cfg.interlacing_type, 'bob')
        self.assertFalse(cfg.odd_field_first)
        self.assertEqual(cfg.output_gamma, '2.4')


class TestAnalogSimulation(unittest.TestCase):
    def setUp(self):
        # Create synthetic test image
        np.random.seed(42)
        self.img = np.random.uniform(0.1, 0.9, (24, 32, 3)).astype(np.float32)

    def test_linearize(self):
        out_direct = filtering.simulate_linearize(self.img, gamma=2.4)
        self.assertEqual(out_direct.shape, self.img.shape)
        self.assertTrue(np.all(np.isfinite(out_direct)))

        # Via simulate_analog dispatcher
        out_none = filtering.simulate_analog(self.img, analog_type='none')
        out_lin = filtering.simulate_analog(self.img, analog_type='linearize')
        np.testing.assert_allclose(out_none, out_direct)
        np.testing.assert_allclose(out_lin, out_direct)

    def test_rgb(self):
        samples = 64
        out = filtering.simulate_rgb(self.img, samples=samples, gamma=2.4, rgb_bandwidth=7.0e6)
        self.assertEqual(out.shape, (24, samples, 3))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertTrue(np.all((out >= 0.0) & (out <= 1.0)))

        # Via dispatcher using default rgb_bandwidth (7.0 MHz)
        out_dispatch = filtering.simulate_analog(self.img, analog_type='rgb', samples=samples)
        np.testing.assert_allclose(out, out_dispatch)

    def test_svideo(self):
        samples = 64
        out = filtering.simulate_svideo(self.img, samples=samples, gamma=2.4, luma_bandwidth=5.6e6, chroma_bandwidth=0.7e6)
        self.assertEqual(out.shape, (24, samples, 3))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertTrue(np.all((out >= 0.0) & (out <= 1.0)))

        # Via dispatcher with aliases using default S-Video bandwidths (5.6 / 0.7 MHz)
        out_svideo = filtering.simulate_analog(self.img, analog_type='svideo', samples=samples)
        out_dash = filtering.simulate_analog(self.img, analog_type='s-video', samples=samples)
        np.testing.assert_allclose(out, out_svideo)
        np.testing.assert_allclose(out, out_dash)

        # NTSC dispatch retains its own defaults (4.0 / 1.0 MHz) when bandwidths are unspecified
        out_ntsc_direct = filtering.simulate_ntsc(
            self.img, samples=samples, gamma=2.4, luma_bandwidth=4.0e6, chroma_bandwidth=1.0e6,
        )
        out_ntsc_dispatch = filtering.simulate_analog(self.img, analog_type='ntsc', samples=samples)
        np.testing.assert_allclose(out_ntsc_direct, out_ntsc_dispatch)

    def test_high_bandwidth_12mhz(self):
        pattern = np.zeros((8, 640, 3), dtype=np.float32)
        pattern[:, ::2, :] = 1.0

        out_rgb_4 = filtering.simulate_rgb(pattern, samples=1800, rgb_bandwidth=4.0e6)
        out_rgb_12 = filtering.simulate_rgb(pattern, samples=1800, rgb_bandwidth=12.0e6)
        out_sv_4 = filtering.simulate_svideo(pattern, samples=1800, luma_bandwidth=4.0e6, chroma_bandwidth=0.7e6)
        out_sv_12 = filtering.simulate_svideo(pattern, samples=1800, luma_bandwidth=12.0e6, chroma_bandwidth=0.7e6)

        for out in (out_rgb_12, out_sv_12):
            self.assertEqual(out.shape, (8, 1800, 3))
            self.assertTrue(np.all(np.isfinite(out)))
            self.assertTrue(np.all((out >= 0.0) & (out <= 1.0)))

        # 12 MHz preserves substantially more high-frequency modulation than 4 MHz
        self.assertGreater(np.ptp(out_rgb_12[4, 200:1600, 0]), np.ptp(out_rgb_4[4, 200:1600, 0]) + 0.5)
        self.assertGreater(np.ptp(out_sv_12[4, 200:1600, 0]), np.ptp(out_sv_4[4, 200:1600, 0]) + 0.5)

        # Solid interior DC is preserved accurately at 12 MHz
        solid = np.full((8, 320, 3), 0.5, dtype=np.float32)
        out_dc = filtering.simulate_rgb(solid, samples=1800, gamma=2.4, rgb_bandwidth=12.0e6)
        np.testing.assert_allclose(out_dc[:, 10:-10], 0.5 ** 2.4, atol=1e-5, rtol=0)

    def test_ntsc_filters(self):
        samples = 64
        for filter_type in ['notch', 'comb', 'adaptive']:
            out = filtering.simulate_ntsc(
                self.img,
                samples=samples,
                gamma=2.4,
                luma_bandwidth=4.0e6,
                chroma_bandwidth=1.0e6,
                ntsc_filter_type=filter_type,
                ntsc_system='standard',
                ntsc_frame_count=0,
            )
            self.assertEqual(out.shape, (24, samples, 3))
            self.assertTrue(np.all(np.isfinite(out)))

    def test_ntsc_systems(self):
        samples = 64
        systems = ['standard', 'nes', 'sms', 'tg16', 'genesis', 'snes', 'saturn', 'ps1', 'n64']
        for sys_name in systems:
            out = filtering.simulate_ntsc(
                self.img,
                samples=samples,
                gamma=2.4,
                ntsc_filter_type='adaptive',
                ntsc_system=sys_name,
                ntsc_frame_count=0,
            )
            self.assertEqual(out.shape, (24, samples, 3))
            self.assertTrue(np.all(np.isfinite(out)))

    def test_ntsc_frame_alternation(self):
        samples = 64
        # For NES, offset_per_frame is 1/3, so frame 0 and frame 1 produce different subcarrier phases
        out_f0 = filtering.simulate_ntsc(self.img, samples=samples, ntsc_system='nes', ntsc_frame_count=0)
        out_f1 = filtering.simulate_ntsc(self.img, samples=samples, ntsc_system='nes', ntsc_frame_count=1)
        self.assertFalse(np.allclose(out_f0, out_f1))

    def test_invalid_analog_type(self):
        with self.assertRaises(ValueError):
            filtering.simulate_analog(self.img, analog_type='unknown_analog')

    def test_ntsc_comb_cross_color_suppression(self):
        from common import RGB_TO_YUV

        # Sample above carrier Nyquist; compare full and low contrast bars.
        for contrast in [1.0, 0.1]:
            with self.subTest(contrast=contrast):
                pattern = np.zeros((16, 256, 3), dtype=np.float32)
                pattern[:, ::2] = contrast
                outputs = {
                    mode: filtering.simulate_ntsc(
                        pattern, samples=900, ntsc_filter_type=mode,
                    )
                    for mode in ['notch', 'comb', 'adaptive']
                }
                errors = {
                    mode: np.linalg.norm(
                        (output @ RGB_TO_YUV.T)[2:-2, 100:800, 1:], axis=-1,
                    ).mean()
                    for mode, output in outputs.items()
                }
                self.assertLess(errors['comb'], errors['notch'] * 0.5)
                self.assertLess(errors['adaptive'], errors['notch'] * 0.5)
                np.testing.assert_allclose(
                    outputs['adaptive'][2:-2, 100:800],
                    outputs['comb'][2:-2, 100:800], atol=1e-5, rtol=0,
                )

        # Verify one-sided directional combing on a 2-scanline-tall striped bar:
        # suppresses cross-color on both boundary scanlines without bleeding outside.
        bar_pattern = np.full((16, 256, 3), 0.25, dtype=np.float32)
        bar_pattern[7:9, ::2] = 1.0
        bar_outputs = {
            mode: filtering.simulate_ntsc(
                bar_pattern, samples=900, ntsc_filter_type=mode,
            )
            for mode in ['notch', 'comb', 'adaptive']
        }
        bar_errors = {
            mode: np.linalg.norm(
                (output @ RGB_TO_YUV.T)[7:9, 100:800, 1:], axis=-1,
            ).mean()
            for mode, output in bar_outputs.items()
        }
        bleed_comb = np.linalg.norm(
            (bar_outputs['comb'] @ RGB_TO_YUV.T)[[6, 9], 100:800, 1:], axis=-1,
        ).mean()
        bleed_adaptive = np.linalg.norm(
            (bar_outputs['adaptive'] @ RGB_TO_YUV.T)[[6, 9], 100:800, 1:], axis=-1,
        ).mean()
        self.assertLess(bar_errors['adaptive'], bar_errors['comb'] * 0.1)
        self.assertGreater(bleed_comb, 0.005)
        self.assertLess(bleed_adaptive, 1e-5)

    def test_ntsc_comb_hanging_dots_reduction(self):
        # Sharp horizontal color boundary (Red top half, Blue bottom half)
        h, w = 16, 32
        edge_pattern = np.zeros((h, w, 3), dtype=np.float32)
        edge_pattern[:8, :] = [1.0, 0.0, 0.0]  # Red
        edge_pattern[8:, :] = [0.0, 0.0, 1.0]  # Blue

        samples = 128
        out_comb = filtering.simulate_ntsc(edge_pattern, samples=samples, ntsc_filter_type='comb')
        out_adapt = filtering.simulate_ntsc(edge_pattern, samples=samples, ntsc_filter_type='adaptive')

        from common import RGB_TO_YUV
        yuv_comb = np.dot(out_comb, RGB_TO_YUV.T)
        yuv_adapt = np.dot(out_adapt, RGB_TO_YUV.T)

        # Measure ripple along the boundary scanlines (y=7 and y=8)
        ripple_comb = np.mean(np.abs(np.diff(yuv_comb[7:9, :, 0], axis=1)))
        ripple_adapt = np.mean(np.abs(np.diff(yuv_adapt[7:9, :, 0], axis=1)))

        # Adaptive directional comb must significantly reduce hanging dots compared to 3-line comb
        self.assertLess(ripple_adapt, ripple_comb)

    def test_ntsc_comb_isolated_line_fallback(self):
        # 1-pixel high horizontal line (Green line on dark background)
        h, w = 16, 32
        line_pattern = np.zeros((h, w, 3), dtype=np.float32)
        line_pattern[8, :] = [0.0, 1.0, 0.0]  # Single green scanline

        samples = 128
        out_notch = filtering.simulate_ntsc(line_pattern, samples=samples, ntsc_filter_type='notch')
        out_comb = filtering.simulate_ntsc(line_pattern, samples=samples, ntsc_filter_type='comb')
        out_adapt = filtering.simulate_ntsc(line_pattern, samples=samples, ntsc_filter_type='adaptive')

        from common import RGB_TO_YUV
        yuv_notch = np.dot(out_notch, RGB_TO_YUV.T)
        yuv_comb = np.dot(out_comb, RGB_TO_YUV.T)
        yuv_adapt = np.dot(out_adapt, RGB_TO_YUV.T)

        ripple_notch = np.mean(np.abs(np.diff(yuv_notch[8, :, 0])))
        ripple_comb = np.mean(np.abs(np.diff(yuv_comb[8, :, 0])))
        ripple_adapt = np.mean(np.abs(np.diff(yuv_adapt[8, :, 0])))

        # On an isolated line, adaptive comb must fall back to notch
        self.assertAlmostEqual(float(ripple_adapt), float(ripple_notch), places=3)
        self.assertLess(ripple_adapt, ripple_comb * 0.5)

        # On adjacent line (y=7), comb induces massive hanging dots; adapt must eliminate them
        ripple_comb_adj = np.mean(np.abs(np.diff(yuv_comb[7, :, 0])))
        ripple_adapt_adj = np.mean(np.abs(np.diff(yuv_adapt[7, :, 0])))
        self.assertGreater(ripple_comb_adj, 0.2)
        self.assertLess(ripple_adapt_adj, 0.01)

    def test_ntsc_comb_complementary_line_fallback(self):
        # Complementary colors are anti-phase too, but must retain their chroma.
        delta = np.array([0.35, -0.413 * 0.35 / 0.587, 0.35], dtype=np.float32)
        for system in ['standard', 'snes', 'genesis']:
            for line_color, background in [
                ([1.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
                ([0.0, 1.0, 0.0], [1.0, 0.0, 1.0]),
                (0.5 + delta, 0.5 - delta),  # Equal-luma complementary colors
            ]:
                with self.subTest(system=system, line_color=line_color):
                    pattern = np.empty((16, 256, 3), dtype=np.float32)
                    pattern[:] = background
                    pattern[8] = line_color
                    outputs = {
                        mode: filtering.simulate_ntsc(
                            pattern, samples=900, ntsc_system=system,
                            ntsc_filter_type=mode,
                        )
                        for mode in ['notch', 'adaptive']
                    }
                    # Exclude the horizontal filter's boundary transients.
                    line = outputs['adaptive'][8, 100:800]
                    np.testing.assert_allclose(
                        line, outputs['notch'][8, 100:800], atol=1e-5, rtol=0,
                    )
                    np.testing.assert_allclose(
                        np.power(line, 1.0 / 2.4).mean(axis=0),
                        line_color, atol=0.02, rtol=0,
                    )

    def test_ntsc_comb_alternating_equal_luma_fallback(self):
        # Alternating chroma and carrier phase can produce repeated composite
        # waveforms, so spatial signature agreement alone cannot justify combing.
        delta = np.array([0.35, -0.413 * 0.35 / 0.587, 0.35], dtype=np.float32)
        pattern = np.empty((16, 256, 3), dtype=np.float32)
        pattern[::2] = 0.5 + delta
        pattern[1::2] = 0.5 - delta
        for system in ['standard', 'snes', 'genesis']:
            with self.subTest(system=system):
                notch = filtering.simulate_ntsc(
                    pattern, samples=900, ntsc_system=system, ntsc_filter_type='notch',
                )
                adaptive = filtering.simulate_ntsc(
                    pattern, samples=900, ntsc_system=system, ntsc_filter_type='adaptive',
                )
                np.testing.assert_allclose(
                    adaptive[2:-2, 100:800], notch[2:-2, 100:800], atol=1e-5, rtol=0,
                )

    def test_ntsc_boundary_safety(self):
        # Image with small height to test boundary conditions
        small_img = np.full((3, 16, 3), 0.5, dtype=np.float32)
        out = filtering.simulate_ntsc(small_img, samples=32, ntsc_filter_type='adaptive')
        self.assertEqual(out.shape, (3, 32, 3))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_ntsc_lagrange_interpolator_invariants(self):
        # Verify algebraic invariants of the 4-tap cubic Lagrange comb interpolator
        import taichi as ti
        import taichi.math as tm

        @ti.kernel
        def eval_kernel(u: float) -> tm.vec4:
            return filtering.lagrange_4tap(u)

        # Nodes relative to midpoint u in [-0.5, 0.5]
        nodes = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float64)
        for u in np.linspace(-0.5, 0.5, 11):
            w_vec = eval_kernel(float(u))
            w = np.array([w_vec.x, w_vec.y, w_vec.z, w_vec.w], dtype=np.float64)

            # 1. Partition of unity and cubic polynomial exactness (degree <= 3)
            for degree in range(4):
                self.assertAlmostEqual(float(np.sum((nodes ** degree) * w)), float(u ** degree), places=6)

            # 2. Bounded Lebesgue constant (L1 norm <= 1.25)
            self.assertLessEqual(float(np.sum(np.abs(w))), 1.25 + 1e-6)

        # 3. Kronecker delta at exact grid points
        w_left = np.array(eval_kernel(-0.5), dtype=np.float64)
        np.testing.assert_allclose(w_left, [0.0, 1.0, 0.0, 0.0], atol=1e-6)

        w_right = np.array(eval_kernel(0.5), dtype=np.float64)
        np.testing.assert_allclose(w_right, [0.0, 0.0, 1.0, 0.0], atol=1e-6)

        # 4. Previously singular carrier multiples (wc = pi at 340, wc = 2*pi at 170) stay finite
        flat = np.full((8, 255, 3), 0.5, dtype=np.float32)
        expected = float(0.5 ** 2.4)
        out_nyquist = filtering.simulate_ntsc(
            flat, samples=340, ntsc_samples=340,
            ntsc_system='nes', ntsc_filter_type='adaptive',
        )
        self.assertTrue(np.all(np.isfinite(out_nyquist)))
        np.testing.assert_allclose(out_nyquist[:, 20:-20], expected, atol=1e-3, rtol=0)

        out_aliased = filtering.simulate_ntsc(
            flat, samples=170, ntsc_samples=170,
            ntsc_system='nes', ntsc_filter_type='adaptive',
        )
        self.assertTrue(np.all(np.isfinite(out_aliased)))

    def test_ntsc_chroma_lpf_carrier_nulls(self):
        # Carrier-locked Hann window of half-width W = 1.5 * samples / periods_per_active_line
        # places spectral nulls near fc (k=3) and 2*fc (k=6).
        for periods in [170.667, 182.044, 187.2]:
            samples = 900.0
            W = 1.5 * samples / periods
            i_bound = int(np.floor(W))
            n = np.arange(-i_bound, i_bound + 1)
            hann = 0.5 + 0.5 * np.cos(np.pi * n / W)
            hann /= np.sum(hann)

            f_c = periods / samples
            h_fc = np.abs(np.sum(hann * np.exp(-2j * np.pi * f_c * n)))
            h_2fc = np.abs(np.sum(hann * np.exp(-2j * np.pi * 2.0 * f_c * n)))

            self.assertLess(h_fc, 0.0003)
            self.assertLess(h_2fc, 0.0007)

    def test_ntsc_interlaced_carrier_phase_patterns(self):
        # Verify 4-field carrier phase patterns at the horizontal start of the first
        # visible line of the active field (line 0 for odd field, line 1 for even field).
        expected_patterns = {
            'snes': [0.0, 2.0 / 3.0, 0.0, 2.0 / 3.0],
            'genesis': [0.0, 0.0, 0.0, 0.0],
            'standard': [0.0, 0.5, 0.5, 0.0],
            'saturn': [0.0, 0.5, 0.5, 0.0],
            'ps1': [0.0, 0.5, 0.5, 0.0],
            'n64': [0.0, 0.5, 0.5, 0.0],
        }

        for system, expected_phases in expected_patterns.items():
            ci = filtering.get_chroma_info(system, 320, 0)
            actual_phases = []
            for frame in range(4):
                active_line = 1 if frame % 2 == 1 else 0
                phase_rad = filtering.eval_chroma_carrier(
                    0.0, active_line, frame,
                    ci.periods_per_active_line, ci.periods_per_line, ci.offset_per_frame,
                    interlaced=True, odd_field_first=True,
                )
                phase_norm = (phase_rad / (2.0 * np.pi)) % 1.0
                actual_phases.append(phase_norm)

            with self.subTest(system=system):
                np.testing.assert_allclose(actual_phases, expected_phases, atol=1e-5)

    def test_ntsc_interlaced_stale_field_phase_invariance(self):
        # In an interlaced weave buffer, the inactive field is stale from (frame - 1).
        # Its carrier phase must not change between its active frame and its stale frame.
        for system in ['standard', 'snes', 'genesis']:
            ci = filtering.get_chroma_info(system, 320, 0)
            # Frame 0: odd field (line 0) active. Frame 1: odd field (line 0) stale.
            phase_f0_line0 = filtering.eval_chroma_carrier(
                0.0, 0, 0, ci.periods_per_active_line, ci.periods_per_line, ci.offset_per_frame,
                interlaced=True, odd_field_first=True,
            )
            phase_f1_line0 = filtering.eval_chroma_carrier(
                0.0, 0, 1, ci.periods_per_active_line, ci.periods_per_line, ci.offset_per_frame,
                interlaced=True, odd_field_first=True,
            )
            self.assertAlmostEqual(phase_f0_line0, phase_f1_line0, places=5)

            # Frame 1: even field (line 1) active. Frame 2: even field (line 1) stale.
            phase_f1_line1 = filtering.eval_chroma_carrier(
                0.0, 1, 1, ci.periods_per_active_line, ci.periods_per_line, ci.offset_per_frame,
                interlaced=True, odd_field_first=True,
            )
            phase_f2_line1 = filtering.eval_chroma_carrier(
                0.0, 1, 2, ci.periods_per_active_line, ci.periods_per_line, ci.offset_per_frame,
                interlaced=True, odd_field_first=True,
            )
            self.assertAlmostEqual(phase_f1_line1, phase_f2_line1, places=5)

    def test_ntsc_interlaced_simulation_runs(self):
        # 480i test image (height > 300 triggers interlacing)
        img_interlaced = np.random.uniform(0.1, 0.9, (480, 32, 3)).astype(np.float32)
        samples = 64
        for itype in ['bob', 'weave', 'off']:
            out = filtering.simulate_ntsc(
                img_interlaced,
                samples=samples,
                interlacing_type=itype,
                odd_field_first=True,
                ntsc_frame_count=0,
            )
            self.assertEqual(out.shape, (480, samples, 3))
            self.assertTrue(np.all(np.isfinite(out)))

    def test_chroma_info_functions(self):
        # Standard
        std = filtering.chroma_info_standard()
        self.assertAlmostEqual(std.periods_per_active_line, filtering.CHROMA_SUBCARRIER * 52.5e-6)
        self.assertAlmostEqual(std.periods_per_line, 227.5)
        self.assertAlmostEqual(std.offset_per_frame, 0.5)

        # NES
        nes = filtering.chroma_info_nes(256.0)
        self.assertAlmostEqual(nes.periods_per_active_line, (4.0 / 6.0) * 256.0)
        self.assertAlmostEqual(nes.periods_per_line, 682.0 / 3.0)
        self.assertAlmostEqual(nes.offset_per_frame, 1.0 / 3.0)

        # SMS
        sms = filtering.chroma_info_sms(256.0)
        self.assertAlmostEqual(sms.periods_per_active_line, (10.0 / 15.0) * 256.0)
        self.assertAlmostEqual(sms.periods_per_line, 228.0)
        self.assertAlmostEqual(sms.offset_per_frame, 0.0)

        # PCE / TG16
        pce_256 = filtering.chroma_info_pce(256.0)
        self.assertAlmostEqual(pce_256.periods_per_active_line, (4.0 / 6.0) * 256.0)
        self.assertAlmostEqual(pce_256.periods_per_line, 227.5)
        self.assertAlmostEqual(pce_256.offset_per_frame, 0.5)

        pce_282 = filtering.chroma_info_pce(282.0)
        self.assertAlmostEqual(pce_282.periods_per_active_line, (4.0 / 6.0) * 282.0)

        pce_300 = filtering.chroma_info_pce(300.0)
        self.assertAlmostEqual(pce_300.periods_per_active_line, (3.0 / 6.0) * 300.0)

        pce_320 = filtering.chroma_info_pce(320.0)
        self.assertAlmostEqual(pce_320.periods_per_active_line, (3.0 / 6.0) * 320.0)
        self.assertAlmostEqual(pce_320.periods_per_line, 227.5)
        self.assertAlmostEqual(pce_320.offset_per_frame, 0.5)

        pce_377 = filtering.chroma_info_pce(377.0)
        self.assertAlmostEqual(pce_377.periods_per_active_line, (3.0 / 6.0) * 377.0)

        pce_512 = filtering.chroma_info_pce(512.0)
        self.assertAlmostEqual(pce_512.periods_per_active_line, (2.0 / 6.0) * 512.0)
        self.assertAlmostEqual(pce_512.periods_per_line, 227.5)
        self.assertAlmostEqual(pce_512.offset_per_frame, 0.5)

        pce_565 = filtering.chroma_info_pce(565.0)
        self.assertAlmostEqual(pce_565.periods_per_active_line, (2.0 / 6.0) * 565.0)

        pce_1120 = filtering.chroma_info_pce(1120.0)
        self.assertAlmostEqual(pce_1120.periods_per_active_line, (1.0 / 6.0) * 1120.0)

        # Genesis
        gen_h32 = filtering.chroma_info_genesis(256.0)
        self.assertAlmostEqual(gen_h32.periods_per_active_line, (10.0 / 15.0) * 256.0)
        self.assertAlmostEqual(gen_h32.periods_per_line, 228.0)
        self.assertAlmostEqual(gen_h32.offset_per_frame, 0.0)

        gen_h40 = filtering.chroma_info_genesis(320.0)
        self.assertAlmostEqual(gen_h40.periods_per_active_line, (8.0 / 15.0) * 320.0)
        self.assertAlmostEqual(gen_h40.periods_per_line, 228.0)
        self.assertAlmostEqual(gen_h40.offset_per_frame, 0.0)

        gen_ares = filtering.chroma_info_genesis(1280.0)
        self.assertAlmostEqual(gen_ares.periods_per_active_line, (2.0 / 15.0) * 1280.0)
        self.assertAlmostEqual(gen_ares.periods_per_active_line, gen_h40.periods_per_active_line)
        self.assertAlmostEqual(gen_ares.periods_per_line, 228.0)
        self.assertAlmostEqual(gen_ares.offset_per_frame, 0.0)

        gen_ares_os = filtering.chroma_info_genesis(1415.0)
        self.assertAlmostEqual(gen_ares_os.periods_per_active_line, (2.0 / 15.0) * 1415.0)

        # SNES
        snes_256 = filtering.chroma_info_snes(256.0)
        self.assertAlmostEqual(snes_256.periods_per_active_line, (4.0 / 6.0) * 256.0)
        self.assertAlmostEqual(snes_256.periods_per_line, 682.0 / 3.0)
        self.assertAlmostEqual(snes_256.offset_per_frame, 1.0 / 3.0)

        snes_512 = filtering.chroma_info_snes(512.0)
        self.assertAlmostEqual(snes_512.periods_per_active_line, (2.0 / 6.0) * 512.0)
        self.assertAlmostEqual(snes_512.periods_per_line, 682.0 / 3.0)
        self.assertAlmostEqual(snes_512.offset_per_frame, 1.0 / 3.0)

        # Saturn
        sat_320 = filtering.chroma_info_saturn(320.0)
        self.assertAlmostEqual(sat_320.periods_per_active_line, (65.0 / (2.0 * 61.0)) * 320.0)
        self.assertAlmostEqual(sat_320.periods_per_line, 227.5)
        self.assertAlmostEqual(sat_320.offset_per_frame, 0.5)

        sat_352 = filtering.chroma_info_saturn(352.0)
        self.assertAlmostEqual(sat_352.periods_per_active_line, 352.0 / 2.0)
        self.assertAlmostEqual(sat_352.periods_per_line, 227.5)
        self.assertAlmostEqual(sat_352.offset_per_frame, 0.5)

        sat_640 = filtering.chroma_info_saturn(640.0)
        self.assertAlmostEqual(sat_640.periods_per_active_line, (65.0 / (4.0 * 61.0)) * 640.0)
        self.assertAlmostEqual(sat_640.periods_per_line, 227.5)
        self.assertAlmostEqual(sat_640.offset_per_frame, 0.5)

        sat_704 = filtering.chroma_info_saturn(704.0)
        self.assertAlmostEqual(sat_704.periods_per_active_line, 704.0 / 4.0)
        self.assertAlmostEqual(sat_704.periods_per_line, 227.5)
        self.assertAlmostEqual(sat_704.offset_per_frame, 0.5)

        # PSX
        psx_256 = filtering.chroma_info_psx(256.0)
        self.assertAlmostEqual(psx_256.periods_per_active_line, 256.0 * 10.0 / 15.0)
        self.assertAlmostEqual(psx_256.periods_per_line, 227.5)
        self.assertAlmostEqual(psx_256.offset_per_frame, 0.5)

        psx_320 = filtering.chroma_info_psx(320.0)
        self.assertAlmostEqual(psx_320.periods_per_active_line, 320.0 * 8.0 / 15.0)
        self.assertAlmostEqual(psx_320.periods_per_line, 227.5)
        self.assertAlmostEqual(psx_320.offset_per_frame, 0.5)

        psx_368 = filtering.chroma_info_psx(368.0)
        self.assertAlmostEqual(psx_368.periods_per_active_line, 368.0 * 7.0 / 15.0)
        self.assertAlmostEqual(psx_368.periods_per_line, 227.5)
        self.assertAlmostEqual(psx_368.offset_per_frame, 0.5)

        psx_512 = filtering.chroma_info_psx(512.0)
        self.assertAlmostEqual(psx_512.periods_per_active_line, 512.0 * 5.0 / 15.0)
        self.assertAlmostEqual(psx_512.periods_per_line, 227.5)
        self.assertAlmostEqual(psx_512.offset_per_frame, 0.5)

        psx_640 = filtering.chroma_info_psx(640.0)
        self.assertAlmostEqual(psx_640.periods_per_active_line, 640.0 * 4.0 / 15.0)
        self.assertAlmostEqual(psx_640.periods_per_line, 227.5)
        self.assertAlmostEqual(psx_640.offset_per_frame, 0.5)

        psx_ares = filtering.chroma_info_psx(2560.0)
        self.assertAlmostEqual(psx_ares.periods_per_active_line, 2560.0 * 1.0 / 15.0)
        self.assertAlmostEqual(psx_ares.periods_per_active_line, psx_640.periods_per_active_line)
        self.assertAlmostEqual(psx_ares.periods_per_line, 227.5)
        self.assertAlmostEqual(psx_ares.offset_per_frame, 0.5)

        psx_ares_os = filtering.chroma_info_psx(2800.0)
        self.assertAlmostEqual(psx_ares_os.periods_per_active_line, 2800.0 * 1.0 / 15.0)

        # N64
        n64 = filtering.chroma_info_n64()
        self.assertAlmostEqual(n64.periods_per_active_line, (640.0 * 227.5) / 773.5)
        self.assertAlmostEqual(n64.periods_per_line, 227.5)
        self.assertAlmostEqual(n64.offset_per_frame, 0.5)

        # get_chroma_info dispatch and aliases
        self.assertEqual(filtering.get_chroma_info('standard', 320.0), std)
        self.assertEqual(filtering.get_chroma_info('unknown', 320.0), std)
        self.assertEqual(filtering.get_chroma_info('nes', 256.0), nes)
        self.assertEqual(filtering.get_chroma_info('sms', 256.0), sms)
        self.assertEqual(filtering.get_chroma_info('pce', 256.0), pce_256)
        self.assertEqual(filtering.get_chroma_info('tg16', 256.0), pce_256)
        self.assertEqual(filtering.get_chroma_info('genesis', 320.0), gen_h40)
        self.assertEqual(filtering.get_chroma_info('megadrive', 320.0), gen_h40)
        self.assertEqual(filtering.get_chroma_info('snes', 256.0), snes_256)
        self.assertEqual(filtering.get_chroma_info('saturn', 352.0), sat_352)
        self.assertEqual(filtering.get_chroma_info('ps1', 320.0), psx_320)
        self.assertEqual(filtering.get_chroma_info('psx', 320.0), psx_320)
        self.assertEqual(filtering.get_chroma_info('n64', 640.0), n64)

    def test_psx_active_line_duration_across_modes(self):
        # These native modes all display 2560 GPU clocks per active line.
        for width in [256, 320, 512, 640]:
            with self.subTest(width=width):
                ci = filtering.get_chroma_info('ps1', width)
                self.assertAlmostEqual(ci.periods_per_active_line, 2560.0 / 15.0)

        # The 368-pixel mode uses seven GPU clocks per pixel.
        ci = filtering.get_chroma_info('ps1', 368)
        self.assertAlmostEqual(ci.periods_per_active_line, 2576.0 / 15.0)

        # Padded captures span 2800 clocks, regardless of pixel-clock mode.
        for width in [280, 350, 400, 560, 700]:
            with self.subTest(capture_width=width):
                ci = filtering.get_chroma_info('ps1', width)
                self.assertAlmostEqual(ci.periods_per_active_line, 2800.0 / 15.0)
                self.assertLess(ci.periods_per_active_line, ci.periods_per_line)
                self.assertAlmostEqual(ci.periods_per_line, 227.5)
                self.assertAlmostEqual(ci.offset_per_frame, 0.5)

    def test_psx_capture_mode_boundaries(self):
        # A width just beyond a padded mode selects the next pixel clock.
        for width, clocks_per_pixel in [(281, 8), (351, 7), (401, 5), (561, 4)]:
            with self.subTest(width=width):
                ci = filtering.get_chroma_info('psx', width)
                self.assertAlmostEqual(
                    ci.periods_per_active_line, width * clocks_per_pixel / 15.0,
                )


class TestScanlineMethods(unittest.TestCase):
    def setUp(self):
        self.img = np.full((24, 32, 3), 0.5, dtype=np.float32)
        self.out_dim = (120, 160, 3)

    def test_sampled_method(self):
        out = spot_sim.simulate_spot(self.img, self.out_dim, 'sampled', 0.9, 0.4, 0.0, 0.0)
        self.assertEqual(out.shape, self.out_dim)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertGreater(float(np.mean(out)), 0.0)

    def test_fast_method(self):
        out = spot_sim.simulate_spot(self.img, self.out_dim, 'fast', 0.9, 0.4, 0.0, 0.0)
        self.assertEqual(out.shape, self.out_dim)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertGreater(float(np.mean(out)), 0.0)

    def test_analytical_method(self):
        out = spot_sim.simulate_spot(self.img, self.out_dim, 'analytical', 0.9, 0.4, 0.0, 0.0)
        self.assertEqual(out.shape, self.out_dim)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertGreater(float(np.mean(out)), 0.0)

    def test_invalid_method(self):
        with self.assertRaises(ValueError):
            spot_sim.simulate_spot(self.img, self.out_dim, 'unknown_method', 0.9, 0.4, 0.0, 0.0)

    def test_overscan_spot_simulation(self):
        img = np.zeros((24, 32, 3), dtype=np.float32)
        img[:, 10:22, :] = 1.0
        out_dim = (120, 160, 3)
        for method in ['fast', 'sampled', 'analytical']:
            with self.subTest(method=method):
                out_overscan = spot_sim.simulate_spot(
                    img, out_dim, method, 0.9, 0.4, 0.05, 0.05,
                )
                self.assertEqual(out_overscan.shape, out_dim)
                self.assertTrue(np.all(np.isfinite(out_overscan)))
                self.assertGreater(float(np.mean(out_overscan)), 0.0)

                out_no_overscan = spot_sim.simulate_spot(
                    img, out_dim, method, 0.9, 0.4, 0.0, 0.0,
                )
                self.assertGreater(float(np.max(np.abs(out_overscan - out_no_overscan))), 1e-3)

    def test_interlaced_spot_simulation(self):
        img_480 = np.full((480, 32, 3), 0.5, dtype=np.float32)
        out_dim = (480, 64, 3)
        for method in ['sampled', 'fast', 'analytical']:
            for itype in ['bob', 'weave', 'off']:
                for frame in [0, 1]:
                    out = spot_sim.simulate_spot(
                        img_480, out_dim, method, 0.9, 0.4, 0.0, 0.0,
                        interlacing_type=itype, odd_field_first=True, frame_count=frame,
                    )
                    self.assertEqual(out.shape, out_dim)
                    self.assertTrue(np.all(np.isfinite(out)))
                    self.assertGreater(float(np.mean(out)), 0.0)

    def test_vga_line_doubling_spot_simulation(self):
        img_200 = np.full((200, 32, 3), 0.5, dtype=np.float32)
        out_dim = (400, 64, 3)
        for method in ['sampled', 'fast', 'analytical']:
            out = spot_sim.simulate_spot(
                img_200, out_dim, method, 0.9, 0.4, 0.0, 0.0,
                interlacing_type='vga',
            )
            self.assertEqual(out.shape, out_dim)
            self.assertTrue(np.all(np.isfinite(out)))
            self.assertGreater(float(np.mean(out)), 0.0)

    def test_vga_progressive_threshold_and_field_invariance(self):
        # Different neighboring rows expose accidental bob field selection.
        for height in [349, 350, 400, 480]:
            img = np.full((height, 8, 3), 0.1, dtype=np.float32)
            img[::2] = 0.8
            out_dim = (height * 2, 16, 3)
            field_in = np.ascontiguousarray(img, dtype=np.float32)
            field_out = np.empty(out_dim, dtype=np.float32)
            energy = np.empty((height, 16, 3), dtype=np.float32)
            width = np.empty((height, 16, 3), dtype=np.float32)

            def render(method, mode, frame=0, odd_first=1):
                if method == 'fast':
                    spot_sim.taichi_spot_fast2_horizontal_fragment(
                        field_in, energy, width, 0.9, 0.4, 0.0, 0.0,
                        out_dim[1] / out_dim[0], mode,
                    )
                    spot_sim.taichi_spot_fast2_vertical_fragment(
                        energy, width, field_out, 0.9, 0.4, 0.0, 0.0,
                        mode, odd_first, frame,
                    )
                else:
                    fragment = (spot_sim.taichi_spot_fragment if method == 'sampled'
                                else spot_sim.taichi_spot_analytical_fragment)
                    fragment(field_in, field_out, 0.9, 0.4, 0.0, 0.0,
                             mode, odd_first, frame)
                return field_out.copy()

            for method in ['sampled', 'analytical', 'fast']:
                with self.subTest(height=height, method=method):
                    progressive = render(method, 3)
                    vga = render(method, 2)
                    self.assertEqual(vga.shape, out_dim)
                    self.assertTrue(np.all(np.isfinite(vga)))
                    self.assertGreater(float(np.mean(vga)), 0.0)
                    if height >= 350:
                        np.testing.assert_allclose(vga, progressive, rtol=1e-5, atol=1e-6)
                    else:
                        self.assertGreater(float(np.max(np.abs(vga - progressive))), 1e-3)

                    for frame, odd_first in [(1, True), (0, False)]:
                        other_phase = render(method, 2, frame, int(odd_first))
                        np.testing.assert_allclose(other_phase, vga, rtol=1e-5, atol=1e-6)


class TestMaskTypes(unittest.TestCase):
    def setUp(self):
        self.img = np.full((120, 160, 3), 0.5, dtype=np.float32)

    def test_subpixel_mask(self):
        for pattern in (-1, 0, 1, 2, 3, 4):
            out = masking.apply_mask(self.img, 'subpixel', pattern, 'slot', 550.0, 1.0)
            self.assertEqual(out.shape, self.img.shape)
            self.assertTrue(np.all(np.isfinite(out)))

        # Explicit 6px (pattern=4) clamps to 5px (pattern=3).
        m5, cov5 = masking.generate_subpixel_mask((2, 120), 3)
        m6, cov6 = masking.generate_subpixel_mask((2, 120), 4)
        np.testing.assert_array_equal(m6, m5)
        self.assertEqual(cov6, cov5)

        # Auto width (-1) targets mask_triads (default 500) clamped to [2, 5].
        for width, expected_pattern in ((960, 0), (1067, 0), (1440, 1), (1920, 2), (2880, 3)):
            auto_m, auto_cov = masking.generate_subpixel_mask((2, width), -1)
            exp_m, exp_cov = masking.generate_subpixel_mask((2, width), expected_pattern)
            np.testing.assert_array_equal(auto_m, exp_m)
            self.assertEqual(auto_cov, exp_cov)

        # Custom target triads steer auto width (e.g. 1920px @ 600t -> 3px, @ 400t -> 5px).
        for triads, expected_pattern in ((600.0, 1), (400.0, 3)):
            auto_m, auto_cov = masking.generate_subpixel_mask((2, 1920), -1, mask_triads=triads)
            exp_m, exp_cov = masking.generate_subpixel_mask((2, 1920), expected_pattern)
            np.testing.assert_array_equal(auto_m, exp_m)
            self.assertEqual(auto_cov, exp_cov)

    def test_bandlimit_mask(self):
        out = masking.apply_mask(self.img, 'bandlimit', 1, 'slot', 550.0, 1.0)
        self.assertEqual(out.shape, self.img.shape)
        self.assertTrue(np.all(np.isfinite(out)))

    def test_dynamic_smoothness_matches_raised_cosine_integration(self):
        # Independently integrate a piecewise-constant RGB grille. Include
        # all optimized kernel branches and widths beyond their support.
        width = 1440
        indices = np.arange(0, width, 37)
        t = (np.arange(32768) + 0.5) * (2.0 / 32768) - 1.0
        weights = (1.0 + np.cos(np.pi * t)) / len(t)
        for triads in (180.0, 360.0, 550.0, 720.0, 800.0):
            for smoothness in (0.0, 0.4, 1.0):
                with self.subTest(triads=triads, smoothness=smoothness):
                    mask, coverage = masking.generate_bandlimit_mask((1, width), triads, smoothness)
                    radius = 3.0 * triads / width * (1.0 + smoothness)
                    centers = 3.0 * triads * (indices + 0.5) / width
                    phosphor = np.floor(centers[:, None] + radius * t).astype(int) % 3
                    expected = np.stack([np.sum((phosphor == c) * weights, axis=1)
                                         for c in range(3)], axis=-1)
                    self.assertEqual(coverage, 3.0)
                    self.assertTrue(np.all(np.isfinite(mask)))
                    self.assertTrue(np.all((mask >= 0.0) & (mask <= 1.0)))
                    np.testing.assert_allclose(mask[0, indices], expected, atol=3e-4)
                    np.testing.assert_allclose(mask.sum(axis=-1), 1.0, atol=2e-6)

    def test_dynamic2_harmonics_bloom_and_smoothness(self):
        width = 1440

        def smoothstep(a, b, x):
            t = np.clip((x - a) / (b - a), 0.0, 1.0)
            return float(t * t * (3.0 - 2.0 * t))

        ones = np.ones((2, width, 3), dtype=np.float32)

        # Case 1: p <= 2.0 -> DC only (identity for all mitigation and smoothness)
        for mit in (0.0, 0.5, 1.0):
            img = np.full((2, width, 3), [0.2, 0.5, 0.9], dtype=np.float32)
            out = masking.apply_dynamic2_mask(img, 720, smoothness=0.0, mitigation=mit)
            self.assertEqual(out.shape, (2, width, 3))
            self.assertEqual(out.dtype, np.float32)
            np.testing.assert_allclose(out, img, atol=1e-6)

        # Case 2: 3.0 <= p <= 4.0 -> pure 1st harmonic (dc0 == 0.5)
        m1 = masking.apply_dynamic2_mask(ones, 400, smoothness=0.0, mitigation=0.0)
        self.assertTrue(np.all((m1 >= -1e-6) & (m1 <= 1.0 + 1e-6)))
        np.testing.assert_allclose(m1.mean(axis=1), 0.5, atol=1e-6)
        spectrum_m1 = np.fft.rfft(m1[0] - 0.5, axis=0) / width
        np.testing.assert_allclose(np.abs(spectrum_m1[400]), 0.25, atol=1e-6)
        np.testing.assert_allclose(np.abs(spectrum_m1[width - 800]), 0.0, atol=1e-6)

        # Case 3: p >= 5.0 -> full 1st + 2nd harmonics (dc0 == 0.375)
        for triads in (288, 180):  # p = 5.0, p = 8.0
            m2 = masking.apply_dynamic2_mask(ones, triads, smoothness=0.0, mitigation=0.0)
            self.assertTrue(np.all((m2 >= -1e-6) & (m2 <= 1.0 + 1e-6)))
            np.testing.assert_allclose(m2.mean(axis=1, dtype=np.float64), 0.375, atol=1e-6)
            spectrum_m2 = np.fft.rfft(m2[0] - 0.375, axis=0) / width
            np.testing.assert_allclose(np.abs(spectrum_m2[triads]), 0.25, atol=1e-6)
            np.testing.assert_allclose(np.abs(spectrum_m2[2 * triads]), 0.0625, atol=1e-6)

        # Midpoint of 2nd harmonic ramp: p = 4.5 (triads = 320) -> t2 = 0.5, dc0 = 0.4375
        m2_mid = masking.apply_dynamic2_mask(ones, 320, smoothness=0.0, mitigation=0.0)
        np.testing.assert_allclose(m2_mid.mean(axis=1, dtype=np.float64), 0.4375, atol=1e-6)
        spec_m2_mid = np.fft.rfft(m2_mid[0] - 0.4375, axis=0) / width
        np.testing.assert_allclose(np.abs(spec_m2_mid[320]), 0.25, atol=1e-6)
        np.testing.assert_allclose(np.abs(spec_m2_mid[640]), 0.03125, atol=1e-6)

        # Case 3b: Transition zone (2.0 < p < 3.0) at both mitigation=1.0 and mitigation=0.0
        # p = 2.5 (triads = 576) -> t1 = 0.5, t2 = 0.0, dc0 = 0.75
        # At mitigation=1.0: uniform post-bloom t1 attenuation -> a1 = 0.5 * min(v, 1 - v)
        rgb_t1 = np.full((1, width, 3), [0.25, 0.50, 0.75], dtype=np.float32)
        out_t1 = masking.apply_dynamic2_mask(rgb_t1, 576, smoothness=0.0, mitigation=1.0)
        np.testing.assert_allclose(out_t1.mean(axis=1, dtype=np.float64), rgb_t1[:, 0], atol=1e-6)
        spec_t1 = np.fft.rfft(out_t1[0] - rgb_t1[0, 0], axis=0) / width
        np.testing.assert_allclose(np.abs(spec_t1[576, 0]), (0.5 * 0.25) / 2.0, atol=1e-6)
        np.testing.assert_allclose(np.abs(spec_t1[576, 1]), (0.5 * 0.50) / 2.0, atol=1e-6)
        np.testing.assert_allclose(np.abs(spec_t1[576, 2]), (0.5 * 0.25) / 2.0, atol=1e-6)

        # At mitigation=0.0: pure linear mask multiplication with no premature blooming
        # Check 1080p/550 (p = 2.618) across rows [0.5, 0.75, 1.0]: scales strictly linearly and white hits 1.0
        levels = np.array([0.50, 0.75, 1.00], dtype=np.float32)
        rgb_nomit = np.broadcast_to(levels[:, None, None], (3, width, 3)).copy()
        out_nomit = masking.apply_dynamic2_mask(rgb_nomit, 550, smoothness=0.0, mitigation=0.0)
        p_550 = width / 550.0
        t1_550 = smoothstep(2.0, 3.0, p_550)
        dc0_550 = 1.0 - 0.5 * t1_550
        np.testing.assert_allclose(
            out_nomit.mean(axis=1, dtype=np.float64),
            np.broadcast_to((levels * dc0_550)[:, None], (3, 3)),
            atol=1e-6,
        )
        # Scaling property: out(pv) == pv * out(1.0) for all pv in [0, 1]
        np.testing.assert_allclose(out_nomit[0], 0.50 * out_nomit[2], atol=1e-5)
        np.testing.assert_allclose(out_nomit[1], 0.75 * out_nomit[2], atol=1e-5)
        # White contrast strictly exceeds 75% gray contrast and peaks reach ~1.0
        self.assertGreater(float(np.ptp(out_nomit[2])), float(np.ptp(out_nomit[1])))
        self.assertGreater(float(out_nomit[2].max()), 1.0 - 1e-3)

        # Case 4: Per-channel harmonic bloom regimes (p = 8.0 -> t1 = 1, t2 = 1, dc0 = 0.375, dc1 = 0.5)
        # Ch0 = 0.25 (<= dc0), Ch1 = 0.45 (dc0 < v <= 0.5), Ch2 = 0.75 (> 0.5)
        rgb = np.full((2, width, 3), [0.25, 0.45, 0.75], dtype=np.float32)
        bloomed = masking.apply_dynamic2_mask(rgb, 180, smoothness=0.0, mitigation=1.0)
        self.assertTrue(np.all((bloomed >= -1e-6) & (bloomed <= 1.0 + 1e-6)))
        np.testing.assert_allclose(bloomed.mean(axis=1, dtype=np.float64), rgb[:, 0], atol=1e-6)
        spec = np.fft.rfft(bloomed[0] - rgb[0, 0], axis=0) / width
        # Ch0 (0.25 <= 0.375): scaled linearly by 0.25 / 0.375 = 2/3 -> a1 = 1/3, a2 = 1/12
        np.testing.assert_allclose(np.abs(spec[180, 0]), (1.0 / 3.0) / 2.0, atol=1e-6)
        np.testing.assert_allclose(np.abs(spec[360, 0]), (1.0 / 12.0) / 2.0, atol=1e-6)
        # Ch1 (0.45 in (0.375, 0.5]): sheds 2nd harmonic first -> a1 = 0.5, a2 = 0.05
        np.testing.assert_allclose(np.abs(spec[180, 1]), 0.5 / 2.0, atol=1e-6)
        np.testing.assert_allclose(np.abs(spec[360, 1]), 0.05 / 2.0, atol=1e-6)
        # Ch2 (0.75 > 0.5): 2nd harmonic gone, 1st harmonic = 1 - 0.75 = 0.25
        np.testing.assert_allclose(np.abs(spec[180, 2]), 0.25 / 2.0, atol=1e-6)
        np.testing.assert_allclose(np.abs(spec[360, 2]), 0.0, atol=1e-6)
        # Finely sampled triad confirms black gaps stay 0.0 and peaks stay 1.0 up to v = 0.50
        mid = np.full((1, width, 3), [0.45, 0.50, 0.75], dtype=np.float32)
        bloomed_fine = masking.apply_dynamic2_mask(mid, 10, smoothness=0.0, mitigation=1.0)
        self.assertLess(float(bloomed_fine[0, :, 0].min()), 1e-3)
        self.assertGreater(float(bloomed_fine[0, :, 0].max()), 1.0 - 1e-3)
        self.assertLess(float(bloomed_fine[0, :, 1].min()), 1e-3)
        self.assertGreater(float(bloomed_fine[0, :, 1].max()), 1.0 - 1e-3)
        self.assertAlmostEqual(float(bloomed_fine[0, :, 2].min()), 0.5, places=3)
        self.assertGreater(float(bloomed_fine[0, :, 2].max()), 1.0 - 1e-3)

        # Case 5: DC-preserving Gaussian smoothness (u, u^4), monotonic contrast, locked brightness
        for triads in (180.0, 288.0, 320.0, 550.0):
            p = width / triads
            t1 = smoothstep(2.0, 3.0, p)
            t2 = smoothstep(4.0, 5.0, p)
            dc0 = 1.0 - 0.5 * t1 - 0.125 * t2
            for mit in (0.0, 0.5, 1.0):
                for val in (0.20, 0.45, 0.67, 0.90):
                    img = np.full((1, width, 3), val, dtype=np.float32)
                    expected_mean = val * (dc0 * (1.0 - mit) + mit)
                    prev_std = float('inf')
                    for smoothness in (0.0, 0.25, 0.5, 0.75, 1.0):
                        with self.subTest(triads=triads, mit=mit, val=val, smoothness=smoothness):
                            out = masking.apply_dynamic2_mask(img, triads, smoothness, mit)
                            self.assertTrue(np.all(np.isfinite(out)))
                            self.assertTrue(np.all((out >= -1e-6) & (out <= 1.0 + 1e-6)))
                            # For integer triad counts, discrete spatial mean is exact across width
                            np.testing.assert_allclose(
                                out.mean(axis=1, dtype=np.float64), expected_mean, atol=1e-6
                            )
                            cur_std = float(out.std())
                            self.assertLessEqual(cur_std, prev_std + 1e-7)
                            prev_std = cur_std
                            if smoothness == 1.0:
                                np.testing.assert_allclose(out, expected_mean, atol=1e-6)

        # Verify exact Gaussian harmonic attenuation factors u and u^4 at smoothness = 0.5
        s = 0.5
        u = 1.0 - s
        smooth_m2 = masking.apply_dynamic2_mask(ones, 180, smoothness=s, mitigation=0.0)
        spec_s = np.fft.rfft(smooth_m2[0] - 0.375, axis=0) / width
        np.testing.assert_allclose(np.abs(spec_s[180]), 0.25 * u, atol=1e-6)
        np.testing.assert_allclose(np.abs(spec_s[360]), 0.0625 * (u ** 4), atol=1e-6)

        # Case 6: Integer pixels-per-triad pixel alignment (phosphor centers at 1/6, 3/6, 5/6)
        p3 = masking.apply_dynamic2_mask(ones, width / 3, smoothness=0.0, mitigation=0.0)
        np.testing.assert_allclose(
            p3[0, :3],
            [[1.0, 0.25, 0.25], [0.25, 1.0, 0.25], [0.25, 0.25, 1.0]],
            atol=1e-6,
        )
        p5 = masking.apply_dynamic2_mask(ones, width / 5, smoothness=0.0, mitigation=0.0)
        self.assertAlmostEqual(float(p5[0, 2, 1]), 1.0, places=6)
        np.testing.assert_allclose(p5[0, 0, 0], p5[0, 4, 2], atol=1e-6)

        # Case 7: Out-of-range pixel values (e.g. slight fp16 overshoot) do not invert mask phase
        overshoot = np.full((1, width, 3), [-0.01, 1.01, 1.2], dtype=np.float32)
        out_over = masking.apply_dynamic2_mask(overshoot, 180, smoothness=0.0, mitigation=1.0)
        np.testing.assert_allclose(out_over, overshoot, atol=1e-6)

    def test_rgb_mask_auto_bloom_and_smoothness(self):
        # Case 1: Explicit 2px (pattern=0) and low-width auto (< 1250px at default 500t) disable the mask
        for width in (960, 1067, 1080, 1234, 1249):
            img = np.full((2, width, 3), [0.2, 0.5, 0.9], dtype=np.float32)
            for mit in (0.0, 0.5, 1.0):
                out_auto = masking.apply_rgb_mask(img, mask_pattern=-1, smoothness=0.0, mitigation=mit)
                self.assertEqual(out_auto.dtype, np.float32)
                np.testing.assert_array_equal(out_auto, img)
        img_1440 = np.full((2, 1440, 3), [0.2, 0.5, 0.9], dtype=np.float32)
        for mit in (0.0, 1.0):
            out_p2 = masking.apply_rgb_mask(img_1440, mask_pattern=0, smoothness=0.0, mitigation=mit)
            np.testing.assert_array_equal(out_p2, img_1440)

        # Case 2: Auto mode (-1) resolves expected integer widths at default 500 triads
        for width, expected_pattern in ((1250, 1), (1440, 1), (1920, 2), (2160, 2), (2560, 3), (2880, 4)):
            img = np.full((1, width, 3), [0.25, 0.45, 0.75], dtype=np.float32)
            out_auto = masking.apply_rgb_mask(img, mask_pattern=-1, smoothness=0.1, mitigation=1.0)
            out_exp = masking.apply_rgb_mask(img, mask_pattern=expected_pattern, smoothness=0.1, mitigation=1.0)
            np.testing.assert_array_equal(out_auto, out_exp)

        # Custom target triads steer auto width (including 1080p 8:7 @ 490t, 1080p cutoff @ 580t, 1440p @ 600t, 4K @ 580t/700t)
        for width, triads, expected_pattern in (
            (1234, 490.0, 1),
            (1440, 570.0, 1),
            (1440, 580.0, 0),  # rounds to p=2 -> off
            (1920, 600.0, 1),
            (2880, 580.0, 3),
            (2880, 700.0, 2),
        ):
            img = np.full((1, width, 3), [0.25, 0.45, 0.75], dtype=np.float32)
            out_auto = masking.apply_rgb_mask(img, mask_pattern=-1, smoothness=0.1, mitigation=1.0, mask_triads=triads)
            out_exp = masking.apply_rgb_mask(img, mask_pattern=expected_pattern, smoothness=0.1, mitigation=1.0)
            np.testing.assert_array_equal(out_auto, out_exp)

        # 5K 4:3 / 4K 16:9 (3840px) auto selects p = 8 (480 triads) beyond manual slider max
        ones_5k = np.ones((1, 3840, 3), dtype=np.float32)
        out_5k = masking.apply_rgb_mask(ones_5k, mask_pattern=-1, smoothness=0.0, mitigation=0.0)
        np.testing.assert_allclose(out_5k[0, :8], out_5k[0, 8:16], atol=1e-6)
        np.testing.assert_allclose(out_5k.mean(axis=1, dtype=np.float64), 0.375, atol=1e-6)
        self.assertAlmostEqual(float(out_5k[0, 4, 1]), 1.0, places=6)

        # Case 3: Exact p = 3 (pattern=1) gives pure zero-crosstalk RGB and optimal linear blending
        ones_1440 = np.ones((2, 1440, 3), dtype=np.float32)
        p3_raw = masking.apply_rgb_mask(ones_1440, mask_pattern=1, smoothness=0.0, mitigation=0.0)
        np.testing.assert_allclose(p3_raw[0, :3], np.eye(3, dtype=np.float32), atol=1e-6)
        np.testing.assert_allclose(p3_raw.mean(axis=1, dtype=np.float64), 1.0 / 3.0, atol=1e-6)

        # Strict linear scaling at mitigation=0.0 and exact optimal blend at mitigation=1.0
        for val in (0.20, 0.50, 0.80):
            img = np.full((1, 1440, 3), val, dtype=np.float32)
            out_nomit = masking.apply_rgb_mask(img, mask_pattern=1, smoothness=0.0, mitigation=0.0)
            np.testing.assert_allclose(out_nomit, val * p3_raw[:1], atol=1e-6)
            out_mit = masking.apply_rgb_mask(img, mask_pattern=1, smoothness=0.0, mitigation=1.0)
            expected = masking.blend_mask(p3_raw[:1], img, 3.0, mitigation=1.0)
            np.testing.assert_allclose(out_mit, expected, atol=1e-6)

        # Case 4: p = 4, 5, 6 (patterns 2, 3, 4) — exact period, G-centering, R/B symmetry,
        # exact spatial mean, strict [0, 1] bounds, and monotonic smoothness
        for pattern in (1, 2, 3, 4):
            p = pattern + 2
            dc0 = (1.0 / 3.0) if p == 3 else 0.375
            width = p * 240  # exact multiple of p
            ones = np.ones((1, width, 3), dtype=np.float32)
            raw = masking.apply_rgb_mask(ones, mask_pattern=pattern, smoothness=0.0, mitigation=0.0)

            # Exact periodicity and integer-centered Green peak with R/B mirror symmetry
            np.testing.assert_allclose(raw[0, :p], raw[0, p:2 * p], atol=1e-6)
            g_center = p // 2
            self.assertAlmostEqual(float(raw[0, g_center, 1]), 1.0, places=6)
            for d in range(1, g_center + 1):
                np.testing.assert_allclose(
                    raw[0, (g_center - d) % p, 0],
                    raw[0, (g_center + d) % p, 2],
                    atol=1e-6,
                )
            if p == 6:
                np.testing.assert_allclose(raw[0, :6].max(axis=0), 1.0, atol=1e-6)
                np.testing.assert_allclose(raw[0, :6].min(axis=0), 0.0, atol=1e-6)

            for mit in (0.0, 0.5, 1.0):
                for val in (0.20, 0.375, 0.45, 0.50, 0.75):
                    img = np.full((1, width, 3), val, dtype=np.float32)
                    expected_mean = val * (dc0 * (1.0 - mit) + mit)
                    prev_std = float('inf')
                    for smoothness in (0.0, 0.25, 0.5, 0.75, 1.0):
                        with self.subTest(p=p, mit=mit, val=val, smoothness=smoothness):
                            out = masking.apply_rgb_mask(img, pattern, smoothness, mit)
                            self.assertTrue(np.all(np.isfinite(out)))
                            self.assertTrue(np.all((out >= -1e-6) & (out <= 1.0 + 1e-6)))
                            np.testing.assert_allclose(
                                out.mean(axis=1, dtype=np.float64), expected_mean, atol=1e-6
                            )
                            cur_std = float(out.std())
                            self.assertLessEqual(cur_std, prev_std + 1e-7)
                            prev_std = cur_std
                            if smoothness == 1.0:
                                np.testing.assert_allclose(out, expected_mean, atol=1e-6)

        # Case 5: Per-channel harmonic bloom at p = 6 keeps troughs at 0.0 up to v = 0.50
        rgb_bloom = np.full((1, 2880, 3), [0.25, 0.50, 0.75], dtype=np.float32)
        out_bloom = masking.apply_rgb_mask(rgb_bloom, mask_pattern=4, smoothness=0.0, mitigation=1.0)
        np.testing.assert_allclose(out_bloom.mean(axis=1, dtype=np.float64), rgb_bloom[:, 0], atol=1e-6)
        self.assertLess(float(out_bloom[0, :, 0].min()), 1e-5)
        self.assertLess(float(out_bloom[0, :, 1].min()), 1e-5)
        self.assertGreater(float(out_bloom[0, :, 1].max()), 1.0 - 1e-5)
        self.assertAlmostEqual(float(out_bloom[0, :, 2].min()), 0.5, places=5)
        self.assertGreater(float(out_bloom[0, :, 2].max()), 1.0 - 1e-5)

        # Case 6: Bit-exact float remainder matches integer modulo across wide viewports
        for width in (1440, 1920, 2880, 3840, 7680):
            coord = (np.arange(width, dtype=np.float32) + np.float32(0.5)) / np.float32(width)
            px = coord * np.float32(width)
            for p_int in (3, 4, 5, 6, 8, 12):
                p_f = np.float32(p_int)
                inv_p = np.float32(1.0) / p_f
                k = np.floor(px) - p_f * np.floor(px * inv_p)
                expected_k = (np.arange(width, dtype=np.int64) % p_int).astype(np.float32)
                np.testing.assert_array_equal(k, expected_k)

        # Case 7: Out-of-range fp16 overshoot does not invert mask phase
        for pattern in (1, 2, 4):
            overshoot = np.full((1, 1440, 3), [-0.01, 1.01, 1.2], dtype=np.float32)
            out_over = masking.apply_rgb_mask(overshoot, mask_pattern=pattern, smoothness=0.0, mitigation=1.0)
            np.testing.assert_allclose(out_over, overshoot, atol=1e-6)

    def test_monochrome_sizes_smoothness_and_brightness(self):
        tiles = ([1, 0], [1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0])
        for pattern, tile in enumerate(tiles):
            period = len(tile)
            white_pixels = sum(tile)
            dark_pixels = period - white_pixels
            for smoothness in (0.0, 0.5, 0.99999, 1.0):
                with self.subTest(pattern=pattern, smoothness=smoothness):
                    expected_tile = [1.0 if x else smoothness for x in tile]
                    expected_cov = period / (white_pixels + dark_pixels * smoothness)
                    # Include a partial repeat and the intended 1440-pixel viewport.
                    for width in (1440, 1441):
                        mask, coverage = masking.generate_monochrome_mask((2, width), pattern, smoothness)
                        self.assertEqual(mask.shape, (2, width, 3))
                        self.assertEqual(mask.dtype, np.float32)
                        expected = np.resize(expected_tile, width).astype(np.float32)
                        for channel in range(3):
                            np.testing.assert_allclose(mask[0, :, channel], expected, atol=1e-6)
                        np.testing.assert_array_equal(mask[0], mask[1])
                        self.assertAlmostEqual(coverage, expected_cov, places=6)

                    mask, coverage = masking.generate_monochrome_mask((2, 1440), pattern, smoothness)
                    np.testing.assert_allclose(mask.mean(axis=(0, 1)), 1 / coverage, atol=3e-5)
                    image = np.full_like(mask, [0.1, 0.3, 0.8])
                    for mitigation in (0.0, 0.5, 1.0):
                        out = masking.apply_mask(image, 'monochrome', pattern,
                                                 mask_mitigation=mitigation,
                                                 mask_smoothness=smoothness)
                        self.assertEqual(out.shape, image.shape)
                        self.assertTrue(np.all(np.isfinite(out)))
                        self.assertTrue(np.all((out >= -1e-6) & (out <= 1.0 + 1e-6)))
                        if smoothness == 1.0:
                            np.testing.assert_array_equal(out, image)
                        elif mitigation == 0.0:
                            np.testing.assert_allclose(out, image * mask, atol=1e-6)
                        elif mitigation == 1.0:
                            np.testing.assert_allclose(out.mean(axis=1), image[:, 0], atol=3e-5)

            # Per-channel spatial contrast decreases monotonically with smoothness.
            image = np.full((2, 1440, 3), [0.1, 0.3, 0.8], dtype=np.float32)
            for mitigation in (0.0, 0.5, 1.0):
                prev_std = np.full((2, 3), float('inf'))
                for smoothness in (0.0, 0.25, 0.5, 0.75, 1.0):
                    out = masking.apply_mask(image, 'monochrome', pattern,
                                             mask_mitigation=mitigation,
                                             mask_smoothness=smoothness)
                    cur_std = out.std(axis=1, dtype=np.float64)
                    self.assertTrue(np.all(cur_std <= prev_std + 1e-6))
                    prev_std = cur_std

        # Auto width (-1) targets mask_triads (default 500) clamped to >= 2.
        for width, expected_pattern in ((640, 0), (960, 0), (1440, 1), (1920, 2), (2880, 4)):
            auto_m, auto_cov = masking.generate_monochrome_mask((2, width), -1)
            exp_m, exp_cov = masking.generate_monochrome_mask((2, width), expected_pattern)
            np.testing.assert_array_equal(auto_m, exp_m)
            self.assertEqual(auto_cov, exp_cov)

        # Custom target triads steer monochrome auto width (e.g. 2880px @ 580t -> 5px, @ 700t -> 4px).
        for triads, expected_pattern in ((580.0, 3), (700.0, 2)):
            auto_m, auto_cov = masking.generate_monochrome_mask((2, 2880), -1, mask_triads=triads)
            exp_m, exp_cov = masking.generate_monochrome_mask((2, 2880), expected_pattern)
            np.testing.assert_array_equal(auto_m, exp_m)
            self.assertEqual(auto_cov, exp_cov)

    def test_dynamic_dispatch_and_unaffected_subpixel(self):
        image = self.img[:, :144]
        for mode in ('rgb', 'dynamic', 'dynamic2', 'bandlimit', 'monochrome'):
            for smoothness in (0.0, 0.5, 1.0):
                out = masking.apply_mask(image, mode, mask_pattern=1, mask_triads=24, mask_smoothness=smoothness)
                self.assertEqual(out.shape, image.shape)
                self.assertTrue(np.all(np.isfinite(out)))
        # dynamic and dynamic2 dispatch to the same harmonic implementation.
        np.testing.assert_array_equal(
            masking.apply_mask(image, 'dynamic', mask_triads=24, mask_smoothness=0.25),
            masking.apply_mask(image, 'dynamic2', mask_triads=24, mask_smoothness=0.25),
        )

        # rgb uses smoothness; explicit width ignores mask_triads while auto (-1) uses it.
        rgb_base = masking.apply_mask(image, 'rgb', mask_pattern=1, mask_triads=24, mask_smoothness=0.0)
        rgb_other_triads = masking.apply_mask(image, 'rgb', mask_pattern=1, mask_triads=600, mask_smoothness=0.0)
        rgb_smooth = masking.apply_mask(image, 'rgb', mask_pattern=1, mask_triads=24, mask_smoothness=0.5)
        np.testing.assert_array_equal(rgb_base, rgb_other_triads)
        self.assertGreater(float(np.abs(rgb_base - rgb_smooth).max()), 0.05)
        rgb_auto_p3 = masking.apply_mask(image, 'rgb', mask_pattern=-1, mask_triads=48.0, mask_smoothness=0.0)
        np.testing.assert_array_equal(rgb_auto_p3, rgb_base)

        # subpixel explicit widths ignore both mask_triads and mask_smoothness;
        # auto width (-1) uses mask_triads and still ignores mask_smoothness.
        for pattern in (0, 1, 2, 3, 4):
            baseline = masking.apply_mask(image, 'subpixel', pattern)
            for smoothness in (0.5, 1.0):
                np.testing.assert_array_equal(
                    masking.apply_mask(image, 'subpixel', pattern, mask_triads=24,
                                       mask_smoothness=smoothness), baseline)
        auto_sub = masking.apply_mask(image, 'subpixel', -1, mask_triads=48.0)
        np.testing.assert_array_equal(auto_sub, masking.apply_mask(image, 'subpixel', 1))
        for smoothness in (0.5, 1.0):
            np.testing.assert_array_equal(
                masking.apply_mask(image, 'subpixel', -1, mask_triads=48.0,
                                   mask_smoothness=smoothness), auto_sub)

        # monochrome explicit widths ignore mask_triads and use mask_smoothness;
        # auto width (-1) uses both mask_triads and mask_smoothness.
        for pattern in (0, 1, 2, 3, 4):
            baseline = masking.apply_mask(image, 'monochrome', pattern)
            np.testing.assert_array_equal(
                masking.apply_mask(image, 'monochrome', pattern, mask_triads=24), baseline)
        auto_mono = masking.apply_mask(image, 'monochrome', -1, mask_triads=48.0, mask_smoothness=0.5)
        np.testing.assert_array_equal(
            auto_mono, masking.apply_mask(image, 'monochrome', 1, mask_smoothness=0.5))
        np.testing.assert_array_equal(
            masking.apply_mask(image, 'monochrome', -1, mask_triads=48.0, mask_smoothness=1.0), image)

    def test_coverage_mask(self):
        out = masking.apply_mask(self.img, 'coverage', 1, 'slot', 550.0, 1.0)
        self.assertEqual(out.shape, self.img.shape)
        self.assertTrue(np.all(np.isfinite(out)))

    def test_additive_mask(self):
        out = masking.apply_mask(self.img, 'additive', 1, 'slot', 550.0, 1.0)
        self.assertEqual(out.shape, self.img.shape)
        self.assertTrue(np.all(np.isfinite(out)))

    def test_tiled_mask(self):
        for tiled_type in ['slot', 'aperture']:
            out = masking.apply_mask(self.img, 'tiled', 1, tiled_type, 550.0, 1.0)
            self.assertEqual(out.shape, self.img.shape)
            self.assertTrue(np.all(np.isfinite(out)))

    def test_none_mask(self):
        out = masking.apply_mask(self.img, 'none', 1, 'slot', 550.0, 1.0)
        np.testing.assert_array_equal(out, self.img)

    def test_blend_mask_brightness_mitigation(self):
        mask = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], dtype=np.float32)
        coverage = 3.0

        for val in [0.0, 0.25, 0.5, 0.75, 1.0]:
            pixel_val = np.full_like(mask, val)
            blended = masking.blend_mask(mask, pixel_val, coverage, mitigation=1.0)
            self.assertAlmostEqual(float(np.mean(blended)), val, places=5)

        pixel_val = np.full_like(mask, 0.6)
        blended_nomit = masking.blend_mask(mask, pixel_val, coverage, mitigation=0.0)
        expected_nomit = pixel_val * mask
        np.testing.assert_allclose(blended_nomit, expected_nomit, atol=1e-5)

        blended_cov1 = masking.blend_mask(mask, pixel_val, 1.0, mitigation=1.0)
        np.testing.assert_allclose(blended_cov1, pixel_val, atol=1e-5)

        import taichi as ti
        import taichi.math as tm

        @ti.kernel
        def eval_blend_taichi(cov: float, mit: float) -> tm.vec3:
            return masking.blend_mask_taichi(
                tm.vec3(1.0, 0.0, 0.0), tm.vec3(0.6, 0.6, 0.6), cov, mit,
            )

        for cov in (0.0, 1.0, 1.0 + 1e-7):
            with self.subTest(taichi_cov=cov):
                res = np.array(eval_blend_taichi(cov, 1.0), dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(res)))
                np.testing.assert_allclose(res, [0.6, 0.6, 0.6], atol=1e-5)

        res_cov3 = np.array(eval_blend_taichi(3.0, 1.0), dtype=np.float32)
        expected_cov3 = masking.blend_mask(
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.6, 0.6, 0.6], dtype=np.float32),
            3.0,
            mitigation=1.0,
        )
        np.testing.assert_allclose(res_cov3, expected_cov3, atol=1e-5)

    def test_mask_amount(self):
        out_mit_full = masking.apply_mask(self.img, 'bandlimit', 1, 'slot', 550.0, 1.0)
        out_mit_zero = masking.apply_mask(self.img, 'bandlimit', 1, 'slot', 550.0, 0.0)
        out_mit_half = masking.apply_mask(self.img, 'bandlimit', 1, 'slot', 550.0, 0.5)

        self.assertTrue(np.all(np.isfinite(out_mit_full)))
        self.assertTrue(np.all(np.isfinite(out_mit_zero)))
        self.assertTrue(np.all(np.isfinite(out_mit_half)))

        self.assertGreater(float(np.mean(out_mit_full)), float(np.mean(out_mit_zero)))
        self.assertGreater(float(np.mean(out_mit_half)), float(np.mean(out_mit_zero)))
        self.assertGreater(float(np.mean(out_mit_full)), float(np.mean(out_mit_half)))


class TestDiffusionTypes(unittest.TestCase):
    def setUp(self):
        self.img = np.zeros((100, 100, 3), dtype=np.float32)
        self.img[40:60, 40:60] = 1.0

    def test_gaussian_diffusion(self):
        out = diffusion.apply_diffusion(self.img, 'gaussian', 0.05, 0.04)
        self.assertEqual(out.shape, self.img.shape)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertAlmostEqual(float(np.mean(out)), float(np.mean(self.img)), places=4)

    def test_box_diffusion(self):
        out = diffusion.apply_diffusion(self.img, 'box', 0.05, 0.04)
        self.assertEqual(out.shape, self.img.shape)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertAlmostEqual(float(np.mean(out)), float(np.mean(self.img)), places=4)

    def test_none_diffusion(self):
        out = diffusion.apply_diffusion(self.img, 'none', 0.05, 0.04)
        np.testing.assert_array_equal(out, self.img)


class TestFullSimulation(unittest.TestCase):
    def setUp(self):
        self.img = np.full((24, 32, 3), 0.5, dtype=np.float32)

    def test_default_simulation_runs(self):
        cfg = SimulationConfig(
            output_resolution=(120, 160),
            samples=320,
        )
        out = sim_taichi.simulate(self.img, config=cfg)
        self.assertEqual(out.shape, (120, 160, 3))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_all_stages_disabled(self):
        cfg = SimulationConfig(
            enable_analog=False,
            enable_masking=False,
            enable_diffusion=False,
            output_resolution=(120, 160),
            scanline_method='fast'
        )
        out = sim_taichi.simulate(self.img, config=cfg)
        self.assertEqual(out.shape, (120, 160, 3))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_all_analog_modes(self):
        for atype in ['linearize', 'rgb', 'svideo', 'ntsc']:
            cfg = SimulationConfig(
                enable_analog=True,
                analog_type=atype,
                enable_masking=False,
                enable_diffusion=False,
                output_resolution=(120, 160),
                samples=320,
                scanline_method='fast'
            )
            out = sim_taichi.simulate(self.img, config=cfg)
            self.assertEqual(out.shape, (120, 160, 3))
            self.assertTrue(np.all(np.isfinite(out)))


class TestOutputGamma(unittest.TestCase):
    def test_linear_to_gamma_values_and_clamping(self):
        img = np.array([[[-0.1, 0.0, 0.01], [0.18, 0.5, 1.0], [0.25, 1.2, 0.75]]], dtype=np.float32)
        for gamma in (2.2, 2.4):
            with self.subTest(gamma=gamma):
                out = common.linear_to_gamma(img, gamma)
                self.assertEqual(out.shape, img.shape)
                self.assertEqual(out.dtype, np.uint8)
                expected = np.around(np.power(np.clip(img, 0.0, 1.0), 1.0 / gamma) * 255).astype(np.uint8)
                np.testing.assert_array_equal(out, expected)
                self.assertEqual(int(out[0, 0, 0]), 0)
                self.assertEqual(int(out[0, 0, 1]), 0)
                self.assertEqual(int(out[0, 1, 2]), 255)
                self.assertEqual(int(out[0, 2, 1]), 255)

    def test_linear_to_output_modes_and_ordering(self):
        ramp = np.linspace(0.0, 1.0, 256, dtype=np.float32).reshape(16, 16, 1)
        ramp_rgb = np.repeat(ramp, 3, axis=2)

        out_srgb = common.linear_to_output(ramp_rgb, 'srgb')
        out_22 = common.linear_to_output(ramp_rgb, '2.2')
        out_24 = common.linear_to_output(ramp_rgb, '2.4')

        np.testing.assert_array_equal(out_srgb, common.linear_to_srgb(ramp_rgb))
        np.testing.assert_array_equal(out_22, common.linear_to_gamma(ramp_rgb, 2.2))
        np.testing.assert_array_equal(out_24, common.linear_to_gamma(ramp_rgb, 2.4))

        # Higher display gamma requires higher encoded code values for interior linear intensities.
        self.assertTrue(np.all(out_24 >= out_22))
        self.assertTrue(np.any(out_24 > out_22))

        # Round-trip through gamma_to_linear stays within 8-bit quantization tolerance.
        for mode, gamma in (('2.2', 2.2), ('2.4', 2.4)):
            encoded = common.linear_to_output(ramp_rgb, mode)
            recovered = common.gamma_to_linear(encoded.astype(np.float32) / 255.0, gamma)
            self.assertTrue(np.all(np.isfinite(recovered)))
            # Max linear error from +/- 0.5/255 gamma-domain rounding is bounded by gamma * (0.5 / 255).
            np.testing.assert_allclose(recovered, ramp_rgb, atol=gamma * (0.5 / 255.0) + 1e-4, rtol=0)

    def test_linear_to_output_invalid(self):
        img = np.zeros((2, 2, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            common.linear_to_output(img, '2.6')


class TestCLIParser(unittest.TestCase):
    def test_parser_defaults(self):
        parser = sim_taichi.build_parser()
        args = parser.parse_args(['in.png', 'out.png'])
        self.assertEqual(args.input, 'in.png')
        self.assertEqual(args.output, 'out.png')
        self.assertEqual(args.scanline_method, DEFAULT_CONFIG.scanline_method)
        self.assertTrue(args.enable_analog)
        self.assertEqual(args.analog_type, 'rgb')
        self.assertEqual(args.rgb_bandwidth, 7.0e6)
        self.assertIsNone(args.luma_bandwidth)
        self.assertIsNone(args.chroma_bandwidth)
        self.assertEqual(args.ntsc_filter_type, 'adaptive')
        self.assertEqual(args.ntsc_luma_trap_depth, 0.0)
        self.assertEqual(args.ntsc_system, 'standard')
        self.assertEqual(args.ntsc_frame_count, 0)
        self.assertTrue(args.masking)
        self.assertTrue(args.diffusion)
        self.assertEqual(args.mask_type, 'rgb')
        self.assertEqual(args.subpixel_mask_pattern, -1)
        self.assertEqual(args.mask_triads, 500.0)
        self.assertEqual(args.diffusion_type, 'gaussian')
        self.assertEqual(args.interlacing_type, 'weave')
        self.assertTrue(args.odd_field_first)
        self.assertEqual(args.output_gamma, 'srgb')

    def test_parser_overrides(self):
        parser = sim_taichi.build_parser()
        args = parser.parse_args([
            'in.png', 'out.png',
            '--scanline-method', 'fast',
            '--no-analog',
            '--analog-type', 'svideo',
            '--rgb-bandwidth', '3.5e6',
            '--luma-bandwidth', '3.8e6',
            '--chroma-bandwidth', '1.2e6',
            '--ntsc-filter-type', 'comb',
            '--ntsc-luma-trap-depth', '32',
            '--ntsc-system', 'snes',
            '--ntsc-frame-count', '1',
            '--interlacing-type', 'bob',
            '--no-odd-field-first',
            '--no-masking',
            '--mask-type', 'dynamic',
            '--mask-pattern', '4',
            '--no-diffusion',
            '--output-resolution', '720', '960',
            '--output-gamma', '2.4',
        ])
        self.assertEqual(args.scanline_method, 'fast')
        self.assertFalse(args.enable_analog)
        self.assertEqual(args.analog_type, 'svideo')
        self.assertEqual(args.rgb_bandwidth, 3.5e6)
        self.assertEqual(args.luma_bandwidth, 3.8e6)
        self.assertEqual(args.chroma_bandwidth, 1.2e6)
        self.assertEqual(args.ntsc_filter_type, 'comb')
        self.assertEqual(args.ntsc_luma_trap_depth, 32.0)
        self.assertEqual(args.ntsc_system, 'snes')
        self.assertEqual(args.ntsc_frame_count, 1)
        self.assertEqual(args.interlacing_type, 'bob')
        self.assertFalse(args.odd_field_first)
        self.assertFalse(args.masking)
        self.assertEqual(args.mask_type, 'dynamic')
        self.assertEqual(args.subpixel_mask_pattern, 4)
        self.assertFalse(args.diffusion)
        self.assertEqual(args.output_resolution, [720, 960])
        self.assertEqual(args.output_gamma, '2.4')


if __name__ == '__main__':
    unittest.main()

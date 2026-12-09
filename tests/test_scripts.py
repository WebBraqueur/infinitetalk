"""Tests des calculs purs du worker et de generate.py (lancement : python -m unittest discover tests)."""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import generate  # noqa: E402
import worker  # noqa: E402


class Fenetres(unittest.TestCase):
    def test_alignement_sur_une_fin_de_fenetre(self):
        self.assertEqual(generate.aligned_frames(1.0), 81)        # 25 images : une fenêtre
        self.assertEqual(generate.aligned_frames(3.24), 81)       # 81 images pile
        self.assertEqual(generate.aligned_frames(3.25), 153)      # 82 images → 81 + 72
        self.assertEqual(generate.aligned_frames(33.41), 873)     # 836 images → 81 + 72 × 11
        for seconds in (0.5, 7.7, 19.9, 33.41, 49.99):
            frames = generate.aligned_frames(seconds)
            self.assertEqual((frames - 81) % 72, 0)
            self.assertGreaterEqual(frames, round(seconds * 25))

    def test_nombre_de_fenetres_et_progression(self):
        self.assertEqual(generate.windows_for(81), 1)
        self.assertEqual(generate.windows_for(873), 12)
        self.assertEqual(generate.frames_after_windows(0, 873), 0)
        self.assertEqual(generate.frames_after_windows(1, 873), 81)
        self.assertEqual(generate.frames_after_windows(12, 873), 873)
        self.assertEqual(generate.frames_after_windows(99, 873), 873)

    def test_interpolation_seulement_si_la_memoire_couvre_3_fois_les_images(self):
        frames, w, h = 873, 720, 1280
        need = 3 * frames * w * h * 3 * 4 * 1.6
        self.assertTrue(generate.interpolation_fits(frames, w, h, int(need) + 1))
        self.assertFalse(generate.interpolation_fits(frames, w, h, int(need) - 1))

    def test_graphe_api(self):
        g = generate.build_graph("i.png", "a.wav", 153, 720, 1280, "sageattn", 10, True, "it")
        self.assertEqual(g["sampler"]["inputs"]["steps"], 4)
        self.assertEqual(g["sampler"]["inputs"]["scheduler"], "euler")
        self.assertEqual(g["sampler"]["inputs"]["shift"], 3.0)
        self.assertEqual(g["embeds"]["inputs"]["audio_scale"], 1.0)
        self.assertEqual(g["i2v"]["inputs"]["colormatch"], "mkl")
        self.assertEqual(g["save"]["inputs"]["frame_rate"], 50)
        api, ids = generate.numeric_ids(g)
        self.assertEqual(api[ids["save"]]["inputs"]["images"], [ids["rife"], 0])
        sans = generate.build_graph("i.png", "a.wav", 153, 720, 1280, "sdpa", 20, False, "it")
        self.assertNotIn("rife", sans)
        self.assertEqual(sans["save"]["inputs"]["frame_rate"], 25)


class Depot(unittest.TestCase):
    def fake(self, codes):
        calls = []

        def run(cmd, capture_output, text):
            code = codes[len(calls)]
            calls.append(cmd)
            return types.SimpleNamespace(stdout=str(code[0]), returncode=code[1])

        clock = {"t": 0.0}
        return calls, run, (lambda s: clock.__setitem__("t", clock["t"] + s)), (lambda: clock["t"])

    def test_rejoue_sur_reseau_429_5xx_puis_reussit(self):
        calls, run, sleep, now = self.fake([(0, 7), (429, 0), (503, 0), (200, 0)])
        self.assertEqual(worker.upload_with_retry("v.mp4", "https://x", run=run, sleep=sleep, clock=now), 200)
        self.assertEqual(len(calls), 4)

    def test_jamais_de_rejeu_sur_un_refus_net(self):
        calls, run, sleep, now = self.fake([(403, 0)])
        with self.assertRaises(RuntimeError):
            worker.upload_with_retry("v.mp4", "https://x", run=run, sleep=sleep, clock=now)
        self.assertEqual(len(calls), 1)

    def test_au_plus_4_essais_dans_960_s(self):
        calls, run, sleep, now = self.fake([(500, 0)] * 10)
        with self.assertRaises(RuntimeError):
            worker.upload_with_retry("v.mp4", "https://x", run=run, sleep=sleep, clock=now)
        self.assertEqual(len(calls), 4)
        self.assertLessEqual(now(), 960)

    def test_regle_de_rejeu(self):
        self.assertTrue(worker.upload_should_retry(0, 28))
        self.assertTrue(worker.upload_should_retry(408, 0))
        self.assertFalse(worker.upload_should_retry(400, 0))
        self.assertFalse(worker.upload_should_retry(404, 0))


class Inactivite(unittest.TestCase):
    def test_arret_rapide_seulement_apres_un_travail_et_sur_indication_du_serveur(self):
        self.assertEqual(worker.idle_limit({"idleExitSeconds": 120}, True), 120)
        self.assertEqual(worker.idle_limit({"idleExitSeconds": 120}, False), worker.IDLE_EXIT_SECONDS)
        self.assertEqual(worker.idle_limit(None, True), worker.IDLE_EXIT_SECONDS)
        self.assertEqual(worker.idle_limit({"idleExitSeconds": 99999}, True), worker.IDLE_EXIT_SECONDS)


if __name__ == "__main__":
    unittest.main()

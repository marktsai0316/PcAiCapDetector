import json
import unittest

from pcaicap import detect, evaluate, report

G = 1024 ** 3


def pc(ram=32, avail=None, bw=40, gpus=(), avx2=True, disk=500):
    return {"os": "test", "notes": [],
            "cpu": {"name": "cpu", "cores": 8, "threads": 16, "avx2": avx2, "avx512": False},
            "ram": {"total_gib": ram, "available_gib": ram * 0.8 if avail is None else avail,
                    "detail": "", "bandwidth_gbs": bw},
            "gpus": [detect._gpu(*g) for g in gpus],
            "disk": {"path": "/x", "total_gib": 1000, "free_gib": disk}}


def run(info, **kw):
    ev = evaluate.evaluate_all(info, evaluate.load_models(), **kw)
    return ev, {r["name"]: r for r in ev["results"]}


class Evaluate(unittest.TestCase):
    def test_size_matches_published_gguf(self):
        m = {x["name"]: x for x in evaluate.load_models()}
        for name, quant, gb in [("Qwen3 8B", "Q4_K_M", 5.03), ("Qwen3 8B", "Q8_0", 8.71),
                                ("Qwen3 30B-A3B (MoE)", "Q4_K_M", 18.56),
                                ("Qwen3 30B-A3B (MoE)", "Q8_0", 32.48)]:
            self.assertAlmostEqual(evaluate.weights_bytes(m[name], quant) / 1e9 / gb, 1, delta=0.02)

    def test_kv_cache(self):
        m = {x["name"]: x for x in evaluate.load_models()}["Llama 3.1 8B"]
        self.assertEqual(evaluate.kv_bytes(m, 8192), G)     # 8K 上下文剛好 1 GiB

    def test_cpu_only(self):
        ev, r = run(pc())
        self.assertEqual(r["Qwen3 8B"]["mode"], "CPU")
        self.assertEqual(r["Llama 3.3 70B"]["rating"], "放不下")
        self.assertGreater(r["Qwen3 30B-A3B (MoE)"]["tps"], r["Qwen3 32B"]["tps"] * 3)

    def test_full_and_partial_gpu(self):
        _, r = run(pc(gpus=[("NVIDIA GeForce RTX 4070", 12, 11)]))
        self.assertEqual(r["Qwen3 8B"]["mode"], "GPU")
        self.assertEqual(r["Qwen3 32B"]["mode"], "GPU+CPU")
        _, cpu = run(pc())
        self.assertGreater(r["Qwen3 8B"]["tps"], cpu["Qwen3 8B"]["tps"] * 5)
        self.assertGreater(r["Qwen3 32B"]["tps"], cpu["Qwen3 32B"]["tps"])

    def test_integrated_gpu_ignored(self):
        ev, _ = run(pc(gpus=[("Intel(R) UHD Graphics 630", 8)]))
        self.assertEqual(ev["capacity"]["vram"], 0)

    def test_low_memory_and_disk_flags(self):
        _, r = run(pc(avail=3, disk=4))
        self.assertFalse(r["Qwen3 8B"]["fits_now"])
        self.assertFalse(r["Qwen3 8B"]["disk_ok"])
        self.assertTrue(r["Qwen3 0.6B"]["fits_now"])

    def test_gpu_lookup(self):
        for name, bw in [("NVIDIA GeForce RTX 4070 Ti SUPER", 672), ("NVIDIA GeForce RTX 4070", 504),
                         ("AMD Radeon RX 6800 XT", 512), ("Intel(R) Arc(TM) A770 Graphics", 560)]:
            self.assertEqual(evaluate.gpu_bandwidth(name), (bw, True))
        self.assertLess(evaluate.gpu_bandwidth("NVIDIA GeForce RTX 4070 Laptop GPU")[0], 504)
        self.assertFalse(evaluate.gpu_bandwidth("Mystery 9000")[1])

    def test_reports_render(self):
        for info in (pc(), pc(ram=4, avail=1, bw=None, avx2=False),
                     pc(gpus=[("NVIDIA <b>", None), ("NVIDIA RTX 5090", 32, 30)])):
            ev, _ = run(info)
            json.dumps(ev)
            self.assertIn("結論", report.text(ev))
            self.assertNotIn("<b>", report.to_html(ev))


class Detect(unittest.TestCase):
    def test_nvidia_smi(self):
        g = detect.parse_nvidia_smi("NVIDIA GeForce RTX 3060, 12288, 11264\nNVIDIA GH200, [N/A], [N/A]\n")
        self.assertEqual((g[0]["vram_gib"], g[0]["vram_free_gib"]), (12, 11))
        self.assertIsNone(g[1]["vram_gib"])

    def test_integrated_names(self):
        for n in ("AMD Radeon(TM) Graphics", "AMD Radeon 780M Graphics", "Intel(R) Iris(R) Xe Graphics",
                  "Intel(R) Arc(TM) Graphics", "Intel(R) Arc(TM) 140V GPU (16GB)"):
            self.assertTrue(detect._gpu(n)["integrated"], n)
        for n in ("Intel(R) Arc(TM) A770 Graphics", "AMD Radeon RX 7600", "NVIDIA GeForce GTX 1650"):
            self.assertFalse(detect._gpu(n)["integrated"], n)

    def test_windows(self):
        d = {"os": "W", "total_kib": 32 * 1024 ** 2, "free_kib": 1024 ** 2,
             "cpu": [{"name": " X ", "cores": 8, "threads": 16}], "dimms": [],
             "gpus": [{"name": "AMD Radeon RX 7800 XT"}, {"name": "Microsoft Basic Display Adapter"},
                      {"name": "NVIDIA GeForce RTX 4090"}],
             "vram": [{"name": "AMD Radeon RX 7800 XT", "bytes": 16 * G}]}
        r = detect.parse_windows(d, [detect._gpu("NVIDIA GeForce RTX 4090", 24, 23)])
        self.assertEqual([(g["name"], g["vram_gib"]) for g in r["gpus"]],
                         [("NVIDIA GeForce RTX 4090", 24), ("AMD Radeon RX 7800 XT", 16)])
        self.assertEqual(r["ram"]["total_gib"], 32)

    def test_linux(self):
        cpu = detect.parse_cpuinfo("".join(
            "processor\t: %d\nmodel name\t: Z\nphysical id\t: 0\ncore id\t: %d\nflags\t: sse avx2\n\n"
            % (i, i // 2) for i in range(4)))
        self.assertEqual((cpu["cores"], cpu["threads"], cpu["avx2"]), (2, 4, True))
        gpus = detect.parse_lspci(
            '0000:01:00.0 "VGA compatible controller" "NVIDIA Corporation" "AD104 [GeForce RTX 4070]" -ra1 "x" "y"\n'
            '0000:00:1f.3 "Audio device" "Intel Corporation" "HDA" "" ""\n')
        self.assertEqual(gpus, {"0000:01:00.0": "NVIDIA GeForce RTX 4070"})


if __name__ == "__main__":
    unittest.main()

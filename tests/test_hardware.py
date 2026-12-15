import json

from aistudio.cli import main
from aistudio.hardware import Gpu, detect, parse_nvidia_smi, recommend_batch_size, render


def _no_torch():
    return "not installed", [], []


def test_parse_nvidia_smi_reads_name_memory_and_driver():
    gpus = parse_nvidia_smi("NVIDIA GeForce RTX 3060, 12288, 551.86\nNVIDIA A100, 81920, 550.1\n")
    assert [g.name for g in gpus] == ["NVIDIA GeForce RTX 3060", "NVIDIA A100"]
    assert gpus[0].memory_gb == 12.0 and gpus[0].driver == "551.86"
    assert gpus[1].memory_gb == 80.0


def test_parse_nvidia_smi_keeps_unknown_memory_as_none():
    gpus = parse_nvidia_smi("Some GPU, [N/A], 1.0\n\n")
    assert len(gpus) == 1 and gpus[0].memory_gb is None


def test_detect_with_a_12gb_card_fits_lora_3b_but_not_7b(tmp_path):
    rep = detect(run=lambda cmd: "NVIDIA GeForce RTX 3060, 12288, 551.86", root=tmp_path, torch_probe=_no_torch)
    fits = {t["tier"]: t["fits"] for t in rep.tiers()}
    assert fits["numpy"] and fits["transformer-finetune"] and fits["qlora-1b-3b"] and fits["lora-3b"]
    assert not fits["lora-7b"]
    assert rep.as_dict()["recommended_batch_size"]["transformer-finetune"] == 32


def test_detect_without_a_gpu_says_so_and_still_fits_cpu_tiers(tmp_path):
    rep = detect(run=lambda cmd: None, root=tmp_path, torch_probe=_no_torch)
    assert rep.gpus == []
    fits = {t["tier"]: t["fits"] for t in rep.tiers()}
    assert fits["numpy"] and fits["embedding-head"] and not fits["transformer-finetune"]
    text = render(rep)
    assert "GPU: none found" in text and "[yes] numpy" in text


def test_torch_gpu_is_used_when_nvidia_smi_has_nothing(tmp_path):
    rep = detect(run=lambda cmd: None, root=tmp_path,
                 torch_probe=lambda: ("2.5", [Gpu(name="cuda0", memory_gb=8.0, vendor="cuda")], []))
    assert rep.best_gpu_memory_gb == 8.0 and rep.torch == "2.5"


def test_batch_sizes_shrink_with_memory():
    sizes = [recommend_batch_size(m, "transformer-finetune") for m in (0, 4, 8, 12, 24)]
    assert sizes == sorted(sizes) and sizes[0] == 4 and sizes[-1] == 64


def test_cli_hardware_json_and_save(tmp_path, capsys):
    out = tmp_path / "hw.json"
    assert main(["hardware", "--json", "--save", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)["output"]  # --json wraps output in the shared envelope
    saved = json.loads(out.read_text())
    assert printed["cpu_count"] >= 1 and saved["tiers"][0]["tier"] == "numpy"

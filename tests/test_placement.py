import struct

import pytest

from unittest.mock import patch

from llm_bench.placement import (
    COMPUTE_OVERHEAD_GIB,
    KV_BYTES_PER_ELEM,
    LlamaDevice,
    estimate_ollama_vram_gib,
    estimate_vram_gib,
    list_llama_devices,
    nvidia_devices,
    parse_device_list,
    plan_placement,
    read_gguf_metadata,
)

GIB = 1024**3

# Verbatim shape of `llama-server --list-devices` on this box.
DEVICE_LIST_OUTPUT = """\
Available devices:
  Vulkan0: NVIDIA GeForce RTX 4090 (24564 MiB, 22987 MiB free)
  Vulkan1: NVIDIA GeForce RTX 4090 (24564 MiB, 23163 MiB free)
"""


def _dev(name, free_gib, total_gib=24.0):
    return LlamaDevice(name=name, description="test", total_gib=total_gib, free_gib=free_gib)


# --------------------------------------------------------------------------
# device discovery


def test_parse_device_list_reads_name_and_free_memory():
    devices = parse_device_list(DEVICE_LIST_OUTPUT)
    assert [d.name for d in devices] == ["Vulkan0", "Vulkan1"]
    assert devices[0].free_gib == pytest.approx(22987 / 1024, rel=1e-6)
    assert devices[0].total_gib == pytest.approx(24564 / 1024, rel=1e-6)
    assert "RTX 4090" in devices[0].description


def test_parse_device_list_ignores_non_device_lines():
    noisy = "ggml_vulkan: found 2 devices\nAvailable devices:\n  CUDA0: X (100 MiB, 50 MiB free)\nbye\n"
    assert [d.name for d in parse_device_list(noisy)] == ["CUDA0"]


def test_parse_device_list_empty_when_backend_reports_nothing():
    assert parse_device_list("Available devices:\n") == []


def test_list_llama_devices_survives_a_broken_binary(tmp_path):
    """Device probing is an optimisation; if it fails the caller must still be
    able to start the server (unpinned) rather than lose the whole run."""
    assert list_llama_devices(tmp_path / "does-not-exist") == []


def test_nvidia_devices_are_named_by_cuda_index_with_free_memory():
    """Ollama is pinned with CUDA_VISIBLE_DEVICES, which takes indices — so
    these devices are named "0"/"1", not "Vulkan0"."""
    samples = [
        {"gpu_index": 0, "mem_total_gb": 24.0, "mem_used_gb": 1.0},
        {"gpu_index": 1, "mem_total_gb": 24.0, "mem_used_gb": 18.0},
    ]
    with patch("llm_bench.gpu_monitor.query_gpus", return_value=samples):
        devices = nvidia_devices()
    assert [d.name for d in devices] == ["0", "1"]
    assert [d.free_gib for d in devices] == [23.0, 6.0]
    assert plan_placement(10.0, devices).devices == ["0"]


def test_nvidia_devices_empty_when_nvidia_smi_is_unavailable():
    with patch("llm_bench.gpu_monitor.query_gpus", side_effect=OSError("no nvidia-smi")):
        assert nvidia_devices() == []


def test_nvidia_devices_skips_a_gpu_with_unreadable_memory():
    samples = [
        {"gpu_index": 0, "mem_total_gb": None, "mem_used_gb": None},
        {"gpu_index": 1, "mem_total_gb": 24.0, "mem_used_gb": 2.0},
    ]
    with patch("llm_bench.gpu_monitor.query_gpus", return_value=samples):
        assert [d.name for d in nvidia_devices()] == ["1"]


def test_ollama_estimate_uses_the_blob_size_plus_overhead():
    assert estimate_ollama_vram_gib(9.6) == pytest.approx(9.6 + COMPUTE_OVERHEAD_GIB)


# --------------------------------------------------------------------------
# placement policy


def test_auto_pins_to_a_single_device_when_the_model_fits():
    """The default: a small model must not be split across GPUs, because a
    layer split makes single-stream decoding slower (each token crosses PCIe)
    while buying capacity the model does not need."""
    placement = plan_placement(6.5, [_dev("Vulkan0", 20.0), _dev("Vulkan1", 23.0)])
    assert placement.devices == ["Vulkan1"], "should pick the emptiest card that fits"
    assert placement.is_pinned


def test_auto_splits_only_when_no_single_device_fits():
    placement = plan_placement(30.0, [_dev("Vulkan0", 22.0), _dev("Vulkan1", 23.0)])
    assert placement.devices is None, "None = let llama.cpp use every device"
    assert not placement.is_pinned
    assert "30" in placement.reason and "split" in placement.reason.lower()


def test_auto_respects_headroom_on_a_borderline_fit():
    devices = [_dev("Vulkan0", 20.0), _dev("Vulkan1", 18.0)]
    assert plan_placement(19.5, devices, headroom_gib=1.0).devices is None
    assert plan_placement(19.5, devices, headroom_gib=0.25).devices == ["Vulkan0"]


def test_single_device_machine_is_never_pinned():
    """With one GPU there is nothing to split across, so pinning would only
    add a flag that can go stale if the device list changes."""
    assert plan_placement(6.5, [_dev("Vulkan0", 23.0)]).devices is None


def test_no_devices_falls_back_to_letting_llama_cpp_decide():
    placement = plan_placement(6.5, [])
    assert placement.devices is None
    assert "could not" in placement.reason.lower()


def test_mode_split_never_pins_even_when_it_would_fit():
    placement = plan_placement(1.0, [_dev("Vulkan0", 23.0), _dev("Vulkan1", 23.0)], mode="split")
    assert placement.devices is None
    assert "requested" in placement.reason.lower()


def test_mode_single_pins_even_when_the_estimate_says_it_will_not_fit():
    """An explicit override must be obeyed — the estimate is only a heuristic,
    and the operator may know better than it does."""
    placement = plan_placement(40.0, [_dev("Vulkan0", 22.0), _dev("Vulkan1", 23.0)], mode="single")
    assert placement.devices == ["Vulkan1"]


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown placement mode"):
        plan_placement(1.0, [_dev("Vulkan0", 23.0)], mode="sideways")


# --------------------------------------------------------------------------
# GGUF metadata + VRAM estimate


def _write_gguf(path, arch="testarch", **fields):
    """Minimal GGUF v3: magic, counts, then uint32 metadata key/value pairs."""
    kv = {"general.architecture": arch}
    kv.update({f"{arch}.{k}": v for k, v in fields.items()})
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, len(kv)))
        for key, value in kv.items():
            f.write(struct.pack("<Q", len(key)))
            f.write(key.encode())
            if isinstance(value, str):
                f.write(struct.pack("<I", 8))
                f.write(struct.pack("<Q", len(value)))
                f.write(value.encode())
            else:
                f.write(struct.pack("<I", 4))
                f.write(struct.pack("<I", value))
    return path


def test_read_gguf_metadata_extracts_architecture_scoped_keys(tmp_path):
    path = _write_gguf(tmp_path / "m.gguf", arch="gemma4", block_count=42, **{"attention.head_count_kv": 2})
    meta = read_gguf_metadata(path)
    assert meta["general.architecture"] == "gemma4"
    assert meta["gemma4.block_count"] == 42
    assert meta["gemma4.attention.head_count_kv"] == 2


def test_read_gguf_metadata_returns_none_for_a_non_gguf_file(tmp_path):
    (tmp_path / "junk.gguf").write_bytes(b"not a gguf at all")
    assert read_gguf_metadata(tmp_path / "junk.gguf") is None


def test_estimate_counts_weights_plus_kv_cache(tmp_path):
    path = _write_gguf(
        tmp_path / "m.gguf",
        arch="gemma4",
        block_count=42,
        **{"attention.head_count_kv": 2, "attention.key_length": 512, "attention.value_length": 512},
    )
    with open(path, "ab") as f:  # pad to a known weight size
        f.write(b"\0" * GIB)

    ctx = 8192
    expected_kv = 42 * 2 * (512 + 512) * ctx * KV_BYTES_PER_ELEM / GIB
    estimate = estimate_vram_gib(path, ctx=ctx)

    weights = path.stat().st_size / GIB
    assert estimate > weights + expected_kv, "must also allow for compute buffers"
    assert estimate == pytest.approx(weights + expected_kv, abs=1.0)


def test_estimate_scales_with_context_length(tmp_path):
    path = _write_gguf(
        tmp_path / "m.gguf",
        arch="a",
        block_count=32,
        **{"attention.head_count_kv": 8, "attention.key_length": 128, "attention.value_length": 128},
    )
    small = estimate_vram_gib(path, ctx=4096)
    large = estimate_vram_gib(path, ctx=131072)
    assert large - small == pytest.approx(32 * 8 * 256 * (131072 - 4096) * KV_BYTES_PER_ELEM / GIB, rel=1e-6)


def test_estimate_derives_head_dim_when_key_length_is_absent(tmp_path):
    """Older GGUFs omit key_length/value_length; head_dim is then
    embedding_length / head_count."""
    path = _write_gguf(
        tmp_path / "m.gguf",
        arch="a",
        block_count=4,
        embedding_length=1024,
        **{"attention.head_count": 8, "attention.head_count_kv": 2},
    )
    kv = 4 * 2 * (128 + 128) * 2048 * KV_BYTES_PER_ELEM / GIB
    assert estimate_vram_gib(path, ctx=2048) == pytest.approx(
        path.stat().st_size / GIB + kv, abs=1.0
    )


def test_estimate_of_a_missing_file_never_pins(tmp_path):
    """Placement must not be what fails a run: an unreadable model yields inf
    so the planner splits, and the real "model file not found" comes from
    llama-server."""
    assert estimate_vram_gib(tmp_path / "gone.gguf", ctx=8192) == float("inf")
    assert plan_placement(
        estimate_vram_gib(tmp_path / "gone.gguf", ctx=8192),
        [_dev("Vulkan0", 23.0), _dev("Vulkan1", 23.0)],
    ).devices is None


def test_estimate_is_conservative_when_metadata_is_unreadable(tmp_path):
    """A model whose KV footprint can't be computed must be over- rather than
    under-estimated, so the planner splits instead of OOM-ing on one card."""
    path = tmp_path / "opaque.gguf"
    path.write_bytes(b"\0" * (2 * GIB))
    assert estimate_vram_gib(path, ctx=8192) > 2.0 * 1.2

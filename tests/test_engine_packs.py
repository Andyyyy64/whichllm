"""Fixed-model engines: their packs, and which memory tier each runs from here."""

import copy
import json
import re
from pathlib import Path

import pytest

from whichllm.engines import load_cards
from whichllm.engines.cards import ENGINE_DIR, CardError, parse_card
from whichllm.engines.packs import pack_fit, pack_options
from whichllm.hardware.apple import default_gpu_working_set_bytes
from whichllm.hardware.types import GPUInfo, HardwareInfo

_GiB = 1024**3
BY_ID = {card.id: card for card in load_cards()}


def _pack(engine: str, model: str, pack: str):
    found = next(m for m in BY_ID[engine].models if m.id == model)
    return next(p for p in found.packs if p.id == pack)


def _machine(
    vram_gb=16, ram_gb=64, cc=(12, 0), vendor="nvidia", os="windows", disk_gb=0
):
    gpus = []
    if vram_gb:
        gpus.append(
            GPUInfo(
                name="GPU",
                vendor=vendor,
                vram_bytes=int(vram_gb * _GiB),
                compute_capability=cc if vendor == "nvidia" else None,
            )
        )
    return HardwareInfo(
        gpus=gpus,
        has_avx2=True,
        ram_bytes=int(ram_gb * _GiB),
        disk_free_bytes=int(disk_gb * _GiB),
        os=os,
    )


def _raw(card_id: str) -> dict:
    return json.loads((ENGINE_DIR / f"{card_id}.json").read_text(encoding="utf-8"))


def test_fixed_model_cards_list_models_and_runners_do_not():
    for card in load_cards():
        if card.kind == "fixed_model":
            assert card.models, card.id
            for model in card.models:
                assert "/" in model.base
                assert model.packs
        else:
            assert card.models == (), card.id


def test_strata_and_maya_carry_their_models():
    strata = {m.base for m in BY_ID["strata"].models}
    maya = {m.base for m in BY_ID["project-maya"].models}

    assert strata == {
        "Qwen/Qwen3.8-Flash-Next",
        "ukisai/Swift1.5-Qwen3.8-Flash-Next",
        "Qwen/Qwen3.6-35B-A3B",
        "Qwen/Qwen4-35B-A3B",
        "ornith-ai/Ornith-1.5-35B-A3B",
        "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "tencent/Hy4.1-flash",
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "inclusionAI/Ling-3.2-air",
        "thinkingmachines/Inkling-2-Mini",
        "meta-models/Muse-Glimmer-1.5-30B",
    }
    assert maya == {
        "zai-org/GLM-5.3-Flash",
        "zai-org/GLM-5.3",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "MiniMaxAI/MiniMax-M3.1-Flash",
        "tencent/Hy4-flash",
        "inclusionAI/Ling-3.2-air",
        "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "thinkingmachines/Inkling-2-Mini",
        "thinkingmachines/Inkling-2-Small",
        "Qwen/Qwen4-35B-A3B",
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.pop("models"), "needs at least one model"),
        (lambda d: d["models"][0]["packs"][0]["requires"].pop("disk_gb"), "disk_gb"),
        (
            lambda d: d["models"][0]["packs"][0].update(
                requires={"disk_gb": 10, "vram_gb": 12}
            ),
            "says no memory it runs with",
        ),
        (
            lambda d: d["models"][0]["packs"][0]["requires"].update(ram_gb=-1),
            "positive number",
        ),
        (
            lambda d: d["models"][0]["packs"].append(
                copy.deepcopy(d["models"][0]["packs"][0])
            ),
            "repeats a pack id",
        ),
        (lambda d: d["models"][0].update(base="not a repo"), "owner/repo"),
        (lambda d: d["models"][0]["packs"][0].update(size=1), "unknown key"),
        (lambda d: d["upstream"].update(track="patch"), "'track' is 'patch'"),
    ],
)
def test_a_broken_fixed_model_card_is_refused(change, message):
    data = _raw("strata")
    change(data)

    with pytest.raises(CardError, match=message):
        parse_card(data, Path("strata.json"))


def test_a_runner_cannot_list_models():
    data = _raw("llama.cpp")
    data["models"] = _raw("strata")["models"]

    with pytest.raises(CardError, match="only a fixed_model card"):
        parse_card(data, Path("llama.cpp.json"))


def test_qwen_q2_0_fits_in_memory_with_enough_ram():
    fit = pack_fit(_pack("strata", "qwen3.8-flash-next", "q2_0"), _machine())

    assert fit.tier == "memory"
    assert fit.reason is None


def test_short_ram_reads_experts_from_the_ssd_only_with_the_documented_gpu():
    pack = _pack("strata", "qwen3.8-flash-next", "q2_0")

    big_card = pack_fit(pack, _machine(vram_gb=24, ram_gb=32))
    small_card = pack_fit(pack, _machine(vram_gb=16, ram_gb=39))

    assert big_card.tier == "ssd"
    assert "from the SSD" in big_card.reason
    assert small_card.tier is None
    assert small_card.reason == "needs 44 GB of RAM, or 32 GB with a 24 GB GPU"


def test_too_little_ram_says_how_much_is_needed():
    fit = pack_fit(_pack("strata", "qwen3.8-flash-next", "iq3_s"), _machine(ram_gb=48))

    assert fit.reason == "needs 60 GB of RAM, this machine has 48 GB"


def test_a_small_gpu_is_refused():
    fit = pack_fit(_pack("strata", "qwen3.8-flash-next", "q2_0"), _machine(vram_gb=8))

    assert fit.reason == "needs a GPU with 12 GB, the largest here has 8 GB"


def test_a_gpu_a_little_under_its_nominal_size_counts_as_that_size():
    pack = _pack("strata", "qwen3.8-flash-next", "q2_0")
    # An RTX 5070 "12 GB" reports 11.9 GiB, an RTX 4090 "24 GB" 23.99.
    assert pack_fit(pack, _machine(vram_gb=11.94)).tier == "memory"
    assert pack_fit(pack, _machine(vram_gb=23.99, ram_gb=32)).tier == "ssd"
    assert pack_fit(pack, _machine(vram_gb=11)).tier is None


def test_a_need_is_compared_as_written():
    coder = _pack("strata", "qwen3.8-flash-next", "coder-iq1_m")
    iq3_s = _pack("strata", "qwen3.8-flash-next", "iq3_s")
    # A 32 GB PC with no integrated GPU reports 31.9 GiB. It counts as 32 GB,
    # and the Coder pack needs 33.
    assert pack_fit(coder, _machine(vram_gb=12, ram_gb=31.9)).tier == "ssd"
    # 59 GB is no size a PC is sold with, so it stays 59.
    assert pack_fit(iq3_s, _machine(ram_gb=59)).reason == (
        "needs 60 GB of RAM, this machine has 59 GB"
    )
    assert pack_fit(iq3_s, _machine(ram_gb=62.7)).tier == "memory"
    # 24 + 96 GB is 120, and Maya-XS of DeepSeek V4.1 needs 128 GB together.
    deepseek = _pack("project-maya", "deepseek-v4.1-flash-1017", "deepseek-maya-xs")
    assert pack_fit(deepseek, _machine(vram_gb=23.99, ram_gb=93.8)).tier == "ssd"
    assert pack_fit(deepseek, _machine(vram_gb=31.8, ram_gb=93.8)).tier == "memory"


def test_a_ram_budget_is_taken_as_given():
    maya = _pack("project-maya", "glm-5.3-flash", "glm-maya-s")
    machine = _machine(vram_gb=16, ram_gb=64)
    machine.ram_budget_bytes = int(31.2 * _GiB)

    assert pack_fit(maya, machine).reason == (
        "needs 32 GB of RAM, this machine has 31 GB"
    )


def test_ram_a_little_under_its_nominal_size_counts_as_that_size():
    maya = _pack("project-maya", "glm-5.3-flash", "glm-maya-s")
    coder = _pack("strata", "qwen3.8-flash-next", "coder-iq1_m")
    # A "32 GB" PC reports about 31.2 GiB, and Maya runs from 32 GB of RAM.
    assert pack_fit(maya, _machine(vram_gb=16, ram_gb=31.2)).tier == "ssd"
    assert pack_fit(maya, _machine(vram_gb=16, ram_gb=24)).reason == (
        "needs 32 GB of RAM, this machine has 24 GB"
    )
    # Strata's Coder needs 33 GB of RAM, more than a 32 GB PC has even on paper,
    # but it reads from the SSD with 32.
    assert pack_fit(coder, _machine(vram_gb=12, ram_gb=31.2)).tier == "ssd"
    # A 24 GB GPU with 64 GB is the PC Maya's docs give for Maya-XS, 88 GB together.
    xs = _pack("project-maya", "glm-5.3-flash", "glm-maya-xs")
    assert pack_fit(xs, _machine(vram_gb=23.99, ram_gb=62.7)).tier == "memory"
    assert pack_fit(xs, _machine(vram_gb=15.9, ram_gb=62.7)).tier == "ssd"


def test_too_little_free_disk_is_refused():
    fit = pack_fit(_pack("strata", "qwen3.8-flash-next", "q2_0"), _machine(disk_gb=50))

    assert fit.reason == "needs 72.4 GB of disk, 50 GB free"


def test_ram_and_vram_together_hold_a_maya_pack():
    pack = _pack("project-maya", "glm-5.3-flash", "glm-maya-s")

    # Maya's docs recommend 128 GB of VRAM and RAM together for Maya-S.
    assert pack_fit(pack, _machine(vram_gb=32, ram_gb=96)).tier == "memory"
    assert pack_fit(pack, _machine(vram_gb=24, ram_gb=96)).tier == "ssd"
    assert pack_fit(pack, _machine(vram_gb=16, ram_gb=64)).tier == "ssd"
    assert pack_fit(pack, _machine(vram_gb=16, ram_gb=16)).reason == (
        "needs 32 GB of RAM, this machine has 16 GB"
    )


def test_unified_memory_counts_once():
    pack = _pack("project-maya", "glm-5.3-flash", "glm-maya-s")
    big_mac = _machine(vram_gb=96, ram_gb=128, vendor="apple", os="darwin")
    # 96 GB of RAM and a 48 GB GPU would hold the 128 GB the pack needs, but
    # on a Mac the GPU's 48 GB are part of the 96.
    mac = _machine(vram_gb=48, ram_gb=96, vendor="apple", os="darwin")
    pc = _machine(vram_gb=48, ram_gb=96)

    assert pack_fit(pack, big_mac).tier == "memory"
    assert pack_fit(pack, pc).tier == "memory"
    assert pack_fit(pack, mac).tier == "ssd"


def _mac(memory_gb):
    gpu_gb = default_gpu_working_set_bytes(memory_gb * _GiB) / _GiB
    return _machine(vram_gb=gpu_gb, ram_gb=memory_gb, vendor="apple", os="darwin")


@pytest.mark.parametrize(
    ("model", "pack", "tiers"),
    [
        # Strata's docs make SQ-10 for a 16 GB Mac, SQ-15 for 24 GB and SQ-20 for 32.
        ("inkling-2-mini", "sq-10", {16: "memory", 24: "memory"}),
        ("inkling-2-mini", "sq-15", {16: None, 24: "memory"}),
        ("inkling-2-mini", "sq-20", {16: None, 24: None, 32: "memory"}),
        # Its Mac guide streams a Qwen3.8 pack that does not stay in memory.
        (
            "qwen3.8-flash-next",
            "q2_0",
            {24: None, 32: "ssd", 64: "ssd", 96: "memory"},
        ),
        ("qwen3.8-flash-next", "iq3_xxs", {24: None, 64: "ssd", 96: "memory"}),
        ("qwen3.8-flash-next", "gyro-s", {32: "ssd", 48: "ssd", 64: "memory"}),
        ("qwen3.8-flash-next", "gyro-m", {96: "ssd", 128: "memory"}),
        ("hy4.1-flash", "gsq-rco-q3_k_s", {48: None, 96: "ssd", 128: "memory"}),
        (
            "deepseek-v4.1-flash-1214",
            "gsq-rco-iq1_s",
            {48: None, 64: "ssd", 128: "memory"},
        ),
    ],
)
def test_a_mac_is_judged_by_its_whole_memory(model, pack, tiers):
    found = _pack("strata", model, pack)

    assert {gb: pack_fit(found, _mac(gb)).tier for gb in tiers} == tiers


def test_a_mac_that_is_too_small_says_which_mac_the_pack_needs():
    fit = pack_fit(_pack("strata", "inkling-2-mini", "sq-15"), _mac(16))

    assert fit.reason == "needs a Mac with 24 GB, this one has 16 GB"


def test_gpu_and_ram_figures_add_up_where_the_gpu_shares_the_ram():
    # SQ-15 takes 4 GB of a GPU and 15 GB of RAM.
    pack = _pack("strata", "inkling-2-mini", "sq-15")
    shared = _machine(vram_gb=16, ram_gb=16, os="linux")
    shared.gpus[0].shared_memory = True
    # A small card has its 4 GB apart, with or without an integrated GPU beside it.
    pc = _machine(vram_gb=4, ram_gb=16)
    both = _machine(vram_gb=4, ram_gb=16)
    both.gpus.append(
        GPUInfo(name="iGPU", vendor="intel", vram_bytes=0, shared_memory=True)
    )

    assert pack_fit(pack, shared).reason == (
        "needs 19 GB of memory shared with the GPU, this machine has 16 GB"
    )
    assert pack_fit(pack, pc).tier == "memory"
    assert pack_fit(pack, both).tier == "memory"


def test_an_apus_carve_out_counts_beside_the_ram():
    # A 128 GB Strix Halo with 96 GB set aside for the GPU shows 32 GB of RAM.
    machine = _machine(vram_gb=96 + 15.6, ram_gb=31.2, vendor="amd", os="linux")
    machine.gpus[0].shared_memory = True
    machine.gpus[0].gtt_bytes = int(15.6 * _GiB)
    compact = _pack("strata", "qwen4-35b-a3b", "compact")
    maya = _pack("project-maya", "glm-5.3-flash", "glm-maya-s")

    # 6 + 27 GB for the first, 128 GB of RAM and VRAM together for the second.
    assert pack_fit(compact, machine).tier == "memory"
    assert pack_fit(maya, machine).tier == "memory"

    # Without the carve-out the GPU's memory is all RAM.
    machine.gpus[0].vram_bytes = machine.gpus[0].gtt_bytes
    assert pack_fit(compact, machine).tier is None
    assert pack_fit(maya, machine).tier == "ssd"


def test_a_ram_budget_caps_the_ram_a_pack_can_use():
    pack = _pack("strata", "qwen3.8-flash-next", "q2_0")
    machine = _machine()
    machine.ram_budget_bytes = 40 * _GiB

    assert pack_fit(pack, machine).tier is None


def test_options_follow_each_models_platforms():
    # Strata runs on Intel Arc, but its Qwen3.6-35B-A3B packs only on CUDA and ROCm.
    options = pack_options(load_cards(), _machine(vendor="intel", os="linux"))
    by_key = {(o.card.id, o.model.id, o.pack.id): o for o in options}

    qwen38 = by_key[("strata", "qwen3.8-flash-next", "q2_0")]
    qwen36 = by_key[("strata", "qwen3.6-35b-a3b", "ud-q4_k_xl")]

    assert qwen38.fit.tier == "memory"
    assert qwen38.platform.accel == "sycl"
    assert qwen36.fit.tier is None
    assert qwen36.fit.reason == "no build for this hardware"


def test_maya_has_a_mac_build_for_glm_flash_and_minimax_only():
    options = pack_options(
        load_cards(), _machine(vram_gb=96, ram_gb=128, vendor="apple", os="darwin")
    )
    maya = {o.model.id: o for o in options if o.card.id == "project-maya"}

    assert maya["glm-5.3-flash"].fit.runs
    assert maya["minimax-m3.1-flash"].fit.runs
    assert maya["glm-5.3"].fit.reason == "no macOS build"
    assert maya["deepseek-v4.1-flash-1017"].fit.reason == "no macOS build"


_NAMED_PC_RE = re.compile(r"-(\d+)G(\d+)G-GGUF$")
_PC_GPUS = (8, 12, 16, 24, 32)
_PC_RAMS = (16, 32, 64, 96, 128)
# Too large for the PC they are named for, which reads some experts from the SSD.
_ABYSS_FROM_SSD = {
    ("deepseek-v4.1-flash-1017", "132G"),
    ("deepseek-v4.1-flash-1017", "139G"),
    ("deepseek-v4.1-flash-1214", "132G"),
    ("deepseek-v4.1-flash-1214", "139G"),
    ("ornith-1.5-397b", "16G64G"),
}


def _abyss_packs_named_for_a_pc():
    for model in BY_ID["abyss"].models:
        for pack in model.packs:
            named = _NAMED_PC_RE.search(pack.repo)
            if named:
                yield pytest.param(
                    model.id,
                    pack,
                    int(named.group(1)),
                    int(named.group(2)),
                    id=f"{model.id}:{pack.id}",
                )


@pytest.mark.parametrize(
    ("model", "pack", "gpu_gb", "ram_gb"), list(_abyss_packs_named_for_a_pc())
)
def test_an_abyss_pack_runs_on_the_pc_it_is_named_for(model, pack, gpu_gb, ram_gb):
    # What such a PC reports: a "64 GB" one has about 62.5 GiB, a "16 GB" GPU 15.8.
    named = _machine(vram_gb=gpu_gb - 0.2, ram_gb=ram_gb * 0.975, os="linux")
    # The next PC down, one GPU size or one RAM size smaller, at its full size.
    less_gpu = _machine(
        vram_gb=_PC_GPUS[_PC_GPUS.index(gpu_gb) - 1], ram_gb=ram_gb, os="linux"
    )
    less_ram = _machine(
        vram_gb=gpu_gb, ram_gb=_PC_RAMS[_PC_RAMS.index(ram_gb) - 1], os="linux"
    )

    fit = pack_fit(pack, named)

    assert fit.tier == ("ssd" if (model, pack.id) in _ABYSS_FROM_SSD else "memory")
    assert pack_fit(pack, less_gpu).tier != "memory"
    assert pack_fit(pack, less_ram).tier != "memory"


def test_a_16_gb_gpu_with_64_gb_gets_the_16g64g_pack_not_the_24g64g():
    # An RTX 5080 PC as Windows reports it. Its 15.9 + 63.3 GiB are within 4% of
    # the 82 GB the card once gave the 24G64G pack, a 24 GB GPU plus the 58 GB
    # memory limit the author tests a 64 GB PC with.
    pc = _machine(vram_gb=15.9, ram_gb=63.3)

    assert pack_fit(_pack("abyss", "qwen3.8-flash-next", "16G64G"), pc).tier == "memory"
    assert pack_fit(_pack("abyss", "qwen3.8-flash-next", "24G64G"), pc).reason == (
        "needs 88 GB of RAM and VRAM together"
    )
    assert pack_fit(_pack("abyss", "ornith-1.5-122b", "24G64G"), pc).tier is None
    fitting = [o for o in pack_options([BY_ID["abyss"]], pc) if o.fit.runs]
    assert len(fitting) == 7


def test_abyss_names_the_setup_a_v41_pack_was_measured_on():
    pack = _pack("abyss", "deepseek-v4.1-flash-1017", "132G")

    assert pack_fit(pack, _machine(vram_gb=24, ram_gb=128)).reason == (
        "needs 96 GB of RAM with a 32 GB GPU"
    )
    assert pack_fit(pack, _machine(vram_gb=32, ram_gb=64)).reason == (
        "needs 96 GB of RAM, this machine has 64 GB"
    )


def test_a_pool_figure_is_not_called_ram_alone():
    pack = _pack("abyss", "glm-5.3-flash", "32G128G")

    assert pack_fit(pack, _machine(vram_gb=24, ram_gb=94)).reason == (
        "needs 160 GB of RAM and VRAM together, or 96 GB of RAM with a 32 GB GPU"
    )


def test_abyss_reads_its_default_file_from_the_ssd_on_a_16_gb_gpu():
    pack = _pack("abyss", "deepseek-v4-flash-0731", "UD-Q2_K_XL")

    assert pack_fit(pack, _machine(vram_gb=32, ram_gb=94)).tier == "memory"
    assert pack_fit(pack, _machine(vram_gb=16, ram_gb=62.5)).tier == "ssd"


def test_abyss_does_not_run_under_wsl_or_on_a_mac():
    linux = _machine(vram_gb=16, ram_gb=62.5, os="linux")
    mac = _machine(vram_gb=96, ram_gb=128, vendor="apple", os="darwin")
    abyss = [BY_ID["abyss"]]

    assert {o.fit.reason for o in pack_options(abyss, linux, wsl=True)} == {
        "does not run under WSL"
    }
    assert {o.fit.reason for o in pack_options(abyss, mac)} == {"no macOS build"}
    assert any(o.fit.tier == "memory" for o in pack_options(abyss, linux))


def test_maya_does_not_run_under_wsl():
    linux = _machine(vram_gb=24, ram_gb=128, os="linux")
    under_wsl = {o.card.id: o.fit for o in pack_options(load_cards(), linux, wsl=True)}
    on_linux = {o.card.id: o.fit for o in pack_options(load_cards(), linux)}

    assert under_wsl["project-maya"].reason == "does not run under WSL"
    assert under_wsl["strata"].runs
    assert on_linux["project-maya"].runs


def test_ds4_needs_a_gpu_that_shares_system_ram():
    pack = _pack("ds4", "qwen4-35b-a3b", "qwen4-35b-q4k")
    desktop = _machine(vram_gb=24, ram_gb=128, os="linux")
    mac = _machine(vram_gb=48, ram_gb=64, vendor="apple", os="darwin")

    assert pack_fit(pack, desktop).reason == (
        "needs a GPU that shares system RAM (a Mac, DGX Spark or Strix Halo)"
    )
    assert pack_fit(pack, mac).tier == "memory"


def test_the_engines_table_counts_the_packs_that_fit():
    from whichllm.engines import availability
    from whichllm.engines.packs import with_packs

    desktop = _machine(vram_gb=16, ram_gb=64, os="linux")
    ds4 = with_packs(availability(BY_ID["ds4"], desktop), desktop)
    strata = with_packs(availability(BY_ID["strata"], desktop), desktop)
    total = sum(len(m.packs) for m in BY_ID["strata"].models)

    assert not ds4.runs
    assert ds4.reason == (
        "no pack fits, needs a GPU that shares system RAM (a Mac, DGX Spark or "
        "Strix Halo)"
    )
    assert strata.runs
    assert strata.reason.endswith(f" of {total} packs fit")


@pytest.mark.parametrize("engine", ["abyss", "ds4", "project-maya", "strata"])
def test_a_pack_in_an_engines_own_format_has_a_known_quality_rating(engine):
    from whichllm.constants import QUANT_QUALITY_PENALTY
    from whichllm.models.gguf import quant_table_key

    for model in BY_ID[engine].models:
        for pack in model.packs:
            key = quant_table_key(pack.quant, QUANT_QUALITY_PENALTY)
            assert key in QUANT_QUALITY_PENALTY, (model.id, pack.id)


def test_no_note_says_a_model_with_packs_has_none():
    for card in BY_ID.values():
        assert "have no packs here yet" not in (card.note or ""), card.id


@pytest.mark.parametrize(
    ("vram_gb", "ram_gb", "tier"), [(8, 32, "ssd"), (10, 32, "memory"), (6, 64, None)]
)
def test_mistral_5_nano_reads_experts_from_the_ssd_on_an_8_gb_gpu(
    vram_gb, ram_gb, tier
):
    pack = _pack("strata", "mistral-5-nano", "compact")

    assert pack_fit(pack, _machine(vram_gb=vram_gb, ram_gb=ram_gb)).tier == tier


@pytest.mark.parametrize(
    ("vram_gb", "ram_gb", "tier"),
    [(8, 128, None), (12, 48, None), (12, 96, "ssd"), (24, 96, "memory")],
)
def test_strata_runs_deepseek_v4_1_flash_from_a_12_gb_gpu(vram_gb, ram_gb, tier):
    pack = _pack("strata", "deepseek-v4.1-flash-1214", "gsq-rco-iq1_s")

    assert pack_fit(pack, _machine(vram_gb=vram_gb, ram_gb=ram_gb)).tier == tier


@pytest.mark.parametrize(
    ("vram_gb", "ram_gb", "tier"),
    [(12, 32, "ssd"), (12, 64, "memory"), (32, 32, "memory"), (8, 64, None)],
)
def test_strata_counts_ram_and_vram_together_for_hy4_1(vram_gb, ram_gb, tier):
    pack = _pack("strata", "hy4.1-flash", "gsq-rco-iq2_xxs")

    assert pack_fit(pack, _machine(vram_gb=vram_gb, ram_gb=ram_gb)).tier == tier


def test_strata_leaves_the_n_gram_table_of_a_qwen4_gguf_on_the_ssd():
    # The 21.8 GB table is not counted, so a 24 GB GPU does not need 43 GB of RAM.
    pack = _pack("strata", "qwen4-35b-a3b", "gsq-rco-q4_k_s")

    assert pack_fit(pack, _machine(vram_gb=24, ram_gb=16)).tier == "memory"
    assert pack_fit(pack, _machine(vram_gb=8, ram_gb=16)).tier is None


def test_inkling_2_small_needs_all_of_its_memory():
    pack = _pack("project-maya", "inkling-2-small", "inkling-2-small-iq1_s-mix")

    # Its engine reads nothing from the SSD.
    assert pack_fit(pack, _machine(vram_gb=24, ram_gb=64)).tier is None
    assert pack_fit(pack, _machine(vram_gb=24, ram_gb=128)).tier == "memory"

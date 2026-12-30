"""Lookup tables that ship apart from the file a row downloads.

Qwen4 uploads put the n-gram table in different places: inside the last part
of a split file (Unsloth), in an "ngram/" folder next to part 1 of a split
whose part 2 is not published under its name (ISTA-DASLab), or in a
".gguf_file" next to a single file that leaves it out (anik-jha, issue #328).
Counting the table into a file that does not hold it booked ISTA-DASLab's
13.4 GB IQ2_S at 1.9 GB of resident weights, and anik-jha's 8.19 GB file at
0.82 GB on 0.6.9.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path

import httpx
import pytest

import whichllm.models.file_sizes as file_sizes
from whichllm.engine.lookup import (
    counts_lookup_table,
    lazy_lookup_bytes,
    leaves_lookup_out,
    resident_params,
    separate_lookup_file,
)
from whichllm.engine.performance import _active_ratio
from whichllm.models.moe_fields import fill_moe_from_shape
from whichllm.engine.placement import Placement
from whichllm.engine.quantization import resident_weight_bytes
from whichllm.engine.recipe import build_recipe
from whichllm.engine.types import CompatibilityResult
from whichllm.models.file_sizes import _lookup_parts_unread, _reuse
from whichllm.models.fetcher import dicts_to_models, models_to_dicts
from whichllm.models.gguf import _extract_gguf_variants, extract_lookup_files
from whichllm.models.shape import ModelShape, parse_model_shape
from whichllm.models.types import GGUFVariant, LookupFile, ModelInfo

CONFIGS = json.loads(
    (Path(__file__).parent / "fixtures" / "model_configs.json").read_text(
        encoding="utf-8"
    )
)
# Qwen4-35B-A3B's n-gram table: 10M rows x 2048, as its config.json declares.
_QWEN4_TABLE = 20_480_786_432
# The table at IQ4_NL (4.5 bits) as Unsloth and anik-jha publish it, and at
# Q8_0 as ISTA-DASLab does: the real files' sizes on the Hub.
_TABLE_IQ4_NL = 11_520_258_240
_TABLE_Q8_0 = 21_760_487_616


def _qwen4_shape() -> ModelShape:
    """Qwen4-35B-A3B's shape as the index carries it (from its config.json)."""
    shape = ModelShape.from_dict(
        {
            "experts_per_token": 8,
            "first_dense_layers": 0,
            "full_kv_bytes_per_token": 20480,
            "hidden_size": 2048,
            "honors_sliding_window": False,
            "intermediate_size": None,
            "lookup_params": _QWEN4_TABLE,
            "max_context": 1048576,
            "model_type": "qwen4_moe_text",
            "moe_intermediate_size": 512,
            "num_experts": 256,
            "num_layers": 40,
            "recurrent_state_bytes": 65863680,
            "shared_expert_intermediate_size": 512,
            "sliding_kv_bytes_per_token": 0,
            "sliding_window": None,
        }
    )
    assert shape is not None
    return shape


def _qwen4(repo: str, siblings: list[tuple[str, int]], params: int) -> ModelInfo:
    data = {"siblings": [{"rfilename": n, "size": s} for n, s in siblings]}
    return ModelInfo(
        id=repo,
        family_id="qwen/qwen4-35b-a3b",
        name=repo.split("/")[-1],
        parameter_count=params,
        is_moe=True,
        shape=_qwen4_shape(),
        gguf_variants=_extract_gguf_variants(data, params),
        lookup_files=extract_lookup_files(data),
    )


def _anik_jha() -> ModelInfo:
    return _qwen4(
        "anik-jha/Qwen4-35B-A3B-10GB-GGUF",
        [
            ("Qwen4-35B-A3B-10GB-REAP25-UD-Q4_K_XL.gguf", 8_186_862_720),
            ("Qwen4-35B-A3B-ngram-table-IQ4_NL.gguf_file", _TABLE_IQ4_NL),
            ("recovery-adapter/Qwen4-35B-A3B-10GB-REAP25-adapter.gguf", 650_000_000),
        ],
        35_000_000_000,
    )


def _ista() -> ModelInfo:
    return _qwen4(
        "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        [
            ("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 13_390_000_000),
            ("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 16_610_000_000),
            ("mmproj-Qwen4-35B-A3B-BF16.gguf", 900_000_000),
            ("ngram/Qwen4-35B-A3B-ngram-BF16.gguf", 40_960_000_000),
            ("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", _TABLE_Q8_0),
        ],
        35_000_000_000,
    )


def _unsloth() -> ModelInfo:
    return _qwen4(
        "unsloth/Qwen4-35B-A3B-GGUF",
        [
            ("UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf", 9_750_000_000),
            ("UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf", _TABLE_IQ4_NL),
            ("engram/Qwen4-35B-A3B-engram-BF16.gguf_file", 40_960_000_000),
            ("engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", _TABLE_IQ4_NL),
        ],
        56_376_690_560,
    )


def _amsach() -> ModelInfo:
    return _qwen4(
        "AmSach/Qwen4-35B-A3B-MAPLE-GGUF",
        [
            ("Qwen4-35B-A3B-MAPLE-128exp-UD-IQ2_S-00001-of-00002.gguf", 7_760_000_000),
            ("Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf", _TABLE_IQ4_NL),
        ],
        35_000_000_000,
    )


def test_a_table_file_next_to_a_single_file_is_found():
    model = _anik_jha()

    assert [v.filename for v in model.gguf_variants] == [
        "Qwen4-35B-A3B-10GB-REAP25-UD-Q4_K_XL.gguf"
    ]
    assert model.lookup_files == (
        LookupFile("Qwen4-35B-A3B-ngram-table-IQ4_NL.gguf_file", _TABLE_IQ4_NL),
    )


def test_a_file_next_to_its_table_file_stays_resident_whole():
    # 0.6.9 booked 0.82 GB here and estimated 1216 tok/s on a 16 GB M5.
    model = _anik_jha()
    variant = model.gguf_variants[0]

    assert resident_weight_bytes(model, variant) == 8_186_862_720


def test_a_guessed_size_next_to_a_table_file_stays_resident_whole():
    # Until the index reads the file's real size, its estimate (22 GB for
    # 35B at Q4_K_XL) must not lose a table the file does not hold.
    model = _anik_jha()
    variant = dataclasses.replace(
        model.gguf_variants[0], file_size_bytes=22_050_000_000, is_estimated=True
    )

    assert lazy_lookup_bytes(model, variant.file_size_bytes, variant) == 0


def _alembic() -> ModelInfo:
    """xero0000/Qwen4-35B-Alembic-v2 before its files' sizes are read."""
    return ModelInfo(
        id="xero0000/Qwen4-35B-Alembic-v2",
        family_id="qwen4-35b-a3b",
        name="Qwen4-35B-Alembic-v2",
        parameter_count=35_000_000_000,
        shape=_qwen4_shape(),
        gguf_variants=[
            GGUFVariant("A-UD-Q4_K_XL.gguf", "Q4_K_XL", 22_050_000_000, True),
            GGUFVariant("A-UD-IQ4_XS.gguf", "IQ4_XS", 19_600_000_000, True),
        ],
    )


def test_a_guess_from_the_name_alone_loses_no_table():
    # 0.6.11 booked 10 GB here and ranked the upload first on 6 GB GPUs.
    model = _alembic()

    for variant in model.gguf_variants:
        assert resident_weight_bytes(model, variant) == variant.file_size_bytes
        assert not leaves_lookup_out(model, variant)


def test_the_index_counts_the_table_in_a_guess_from_the_name():
    model = _alembic()

    asyncio.run(file_sizes.fill_file_sizes([model], max_requests=0))

    q4, iq4 = model.gguf_variants
    assert q4.is_estimated and iq4.is_estimated
    # The real files are 37.0 and 32.0 GB.
    assert q4.file_size_bytes == pytest.approx(35.0e9, rel=0.01)
    assert iq4.file_size_bytes == pytest.approx(31.1e9, rel=0.01)
    assert resident_weight_bytes(model, q4) == pytest.approx(22.05e9, rel=0.01)
    assert resident_weight_bytes(model, iq4) == pytest.approx(19.6e9, rel=0.01)


def test_the_index_adds_no_table_to_files_that_leave_it_out():
    apart = _anik_jha()
    apart.gguf_variants[0].is_estimated = True
    # The Hub totals 35.9B parameters in the file, which is the model alone.
    counted = _alembic()
    counted.parameter_count = 35_900_000_000
    before = [v.file_size_bytes for m in (apart, counted) for v in m.gguf_variants]

    asyncio.run(file_sizes.fill_file_sizes([apart, counted], max_requests=0))

    assert before == [
        v.file_size_bytes for m in (apart, counted) for v in m.gguf_variants
    ]


def test_sizes_of_models_with_a_table_are_read_first(monkeypatch):
    asked = []

    async def fake_get(client, url, **kwargs):
        asked.append(url.split("/api/models/", 1)[1])
        return httpx.Response(404, request=httpx.Request("GET", url))

    monkeypatch.setattr(file_sizes, "get_with_retries", fake_get)
    popular = ModelInfo(
        id="org/Popular-8B-GGUF",
        family_id="popular-8b",
        name="Popular-8B-GGUF",
        parameter_count=8_000_000_000,
        downloads=1_000_000,
        gguf_variants=[GGUFVariant("p-Q4_K_M.gguf", "Q4_K_M", 5_000_000_000, True)],
    )

    asyncio.run(file_sizes.fill_file_sizes([popular, _alembic()], max_requests=1))

    assert asked == ["xero0000/Qwen4-35B-Alembic-v2"]


def test_part_one_of_a_split_whose_table_ships_apart_stays_resident_whole():
    model = _ista()
    iq2 = next(v for v in model.gguf_variants if v.quant_type == "IQ2_S")

    assert iq2.parts_missing
    # main booked 13.4 GB at 1.9 GB before the parts were read.
    assert resident_weight_bytes(model, iq2) == 13_390_000_000
    assert [f.filename for f in model.lookup_files] == [
        "ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    ]


def test_the_last_part_of_a_split_that_is_the_table_is_left_on_disk():
    model = _unsloth()
    variant = model.gguf_variants[0]

    assert not variant.parts_missing
    assert variant.part_bytes == (9_750_000_000, _TABLE_IQ4_NL)
    assert resident_weight_bytes(model, variant) == 9_750_000_000
    assert separate_lookup_file(model, variant) is None


def _split(*sizes: int) -> GGUFVariant:
    n = len(sizes)
    return GGUFVariant(
        f"x-Q8_0-00001-of-0000{n}.gguf", "Q8_0", sum(sizes), part_bytes=sizes
    )


def test_a_table_part_in_the_middle_of_a_split_is_left_on_disk():
    # orcarouter's Flash-Next Q8_0 has the table at Q8_0 as part 2 of 5.
    model = dataclasses.replace(_flash_next_model(), gguf_variants=[])
    variant = _split(30_000_000_000, 54_400_261_312, 49_000_000_000, 41_000_000_000)

    assert lazy_lookup_bytes(model, variant.file_size_bytes, variant) == (
        54_400_261_312
    )


def test_a_part_near_a_table_size_is_not_taken_for_the_table():
    # orcarouter's IQ2_M part 2 is 110 MB off the Q5_0 table: weights with it,
    # so the share-of-file estimate applies as before.
    model = _flash_next_model()
    near = _split(44_779_000_000, 35_310_443_840)
    plain = dataclasses.replace(near, part_bytes=())

    assert lazy_lookup_bytes(model, near.file_size_bytes, near) == (
        lazy_lookup_bytes(model, plain.file_size_bytes, plain)
    )


def _flash_next_model() -> ModelInfo:
    shape = parse_model_shape(CONFIGS["Qwen/Qwen3.8-Flash-Next"])
    return ModelInfo(
        id="ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
        family_id="qwen/qwen3.8-flash-next",
        name="x",
        parameter_count=125_743_653_760,
        is_moe=True,
        shape=shape,
    )


def test_a_two_bit_table_copy_is_not_the_one_named():
    # barozp publishes the table at IQ4_NL and at Q2_0 next to part 1 files.
    model = _qwen4(
        "barozp/Qwen4-33B-A3B-Pruned-GGUF",
        [
            ("IQ2_S/Qwen4-33B-A3B-Pruned-IQ2_S-00001-of-00002.gguf", 12_250_000_000),
            ("engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", _TABLE_IQ4_NL),
            ("engram/Qwen4-35B-A3B-engram-Q2_0.gguf_file", 5_760_000_000),
        ],
        35_000_000_000,
    )

    table = separate_lookup_file(model, model.gguf_variants[0])

    assert table is not None
    assert table.filename == "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"


def test_a_shared_table_part_counts_as_the_table_file():
    model = _amsach()
    variant = model.gguf_variants[0]

    assert variant.filename.startswith("Qwen4-35B-A3B-MAPLE-128exp")
    assert variant.parts_missing
    assert resident_weight_bytes(model, variant) == 7_760_000_000
    assert separate_lookup_file(model, variant) == LookupFile(
        "Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf", _TABLE_IQ4_NL
    )


def test_flash_next_keeps_its_table_in_part_two():
    # ISTA-DASLab's Flash-Next pack: part 2 of each split is the 51.2B table
    # at 4.5 bits, which the old share-of-file estimate also took out.
    data = {
        "siblings": [
            {
                "rfilename": "IQ2_XS/x-IQ2_XS-00001-of-00002.gguf",
                "size": 39_230_000_000,
            },
            {
                "rfilename": "IQ2_XS/x-IQ2_XS-00002-of-00002.gguf",
                "size": 28_800_138_432,
            },
        ]
    }
    model = dataclasses.replace(
        _flash_next_model(),
        gguf_variants=_extract_gguf_variants(data, 125_743_653_760),
    )
    variant = model.gguf_variants[0]

    assert variant.part_bytes == (39_230_000_000, 28_800_138_432)
    assert resident_weight_bytes(model, variant) == 39_230_000_000


def _row(model: ModelInfo, variant: GGUFVariant) -> CompatibilityResult:
    return CompatibilityResult(
        model=model,
        gguf_variant=variant,
        can_run=True,
        vram_required_bytes=0,
        vram_available_bytes=0,
        placement=Placement("gpu", variant.file_size_bytes, 0, n_gpu_layers=40),
    )


def test_the_recipe_points_llama_cpp_at_the_table_file():
    model = _ista()
    iq2 = next(v for v in model.gguf_variants if v.quant_type == "IQ2_S")

    recipe = build_recipe(_row(model, iq2), 4096)

    assert recipe is not None
    assert recipe.lookup_file == "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
    assert recipe.llama_cpp.endswith("--ple ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf")
    assert any(
        "hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF "
        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" in note
        for note in recipe.notes
    )


def test_a_file_that_carries_its_table_gets_no_ple():
    model = _unsloth()
    recipe = build_recipe(_row(model, model.gguf_variants[0]), 4096)

    assert recipe is not None
    assert "--ple" not in recipe.llama_cpp
    assert recipe.lookup_file is None


def test_a_file_without_its_table_and_no_table_file_says_so():
    # agentionai's Gyro-Coder repo has only "-noPLE" builds.
    model = _qwen4(
        "agentionai/Qwen3.8-Flash-Next-Gyro-Coder-GGUF",
        [("Qwen3.8-Flash-Next-Gyro-Coder-TQ2_0-noPLE.gguf", 21_396_471_008)],
        65_314_218_880,
    )
    variant = model.gguf_variants[0]

    assert leaves_lookup_out(model, variant)
    recipe = build_recipe(_row(model, variant), 4096)
    assert recipe is not None
    assert "--ple" not in recipe.llama_cpp
    assert any("no file of the table alone" in note for note in recipe.notes)


def test_split_parts_and_table_files_survive_the_index():
    models = [_ista(), _unsloth()]

    restored = dicts_to_models(models_to_dicts(models))

    for before, after in zip(models, restored, strict=True):
        assert after.lookup_files == before.lookup_files
        assert [(v.parts_missing, v.part_bytes) for v in after.gguf_variants] == [
            (v.parts_missing, v.part_bytes) for v in before.gguf_variants
        ]


def test_models_without_a_lookup_table_keep_their_index_entries():
    model = dataclasses.replace(_unsloth(), shape=None)

    (entry,) = models_to_dicts([model])

    assert "lookup_files" not in entry
    assert all(
        "part_bytes" not in v and "parts_missing" not in v
        for v in entry["gguf_variants"]
    )


def test_an_old_index_entry_reads_without_parts_or_table_files():
    entry = models_to_dicts([_unsloth()])[0]
    for variant in entry["gguf_variants"]:
        variant.pop("part_bytes", None)
        variant.pop("parts_missing", None)
    entry.pop("lookup_files")

    (model,) = dicts_to_models([entry])

    assert model.lookup_files == ()
    assert model.gguf_variants[0].part_bytes == ()


def test_a_lookup_model_from_an_old_index_is_read_again_once():
    model = _unsloth()
    entry = models_to_dicts([model])[0]
    old = {k: v for k, v in entry.items() if k != "lookup_files"}

    assert _lookup_parts_unread(model, old)
    assert not _lookup_parts_unread(model, entry)
    # A model without a lookup table reuses its sizes as before.
    plain = dataclasses.replace(model, shape=None)
    assert not _lookup_parts_unread(plain, old)


def test_reused_sizes_keep_the_parts_and_the_table_files():
    built = _unsloth()
    prior = models_to_dicts([built])[0]
    listed = dataclasses.replace(
        built,
        gguf_variants=[
            dataclasses.replace(v, file_size_bytes=0, part_bytes=())
            for v in built.gguf_variants
        ],
        lookup_files=tuple(LookupFile(f.filename) for f in built.lookup_files),
    )

    assert _reuse(listed, prior)
    assert listed.gguf_variants[0].part_bytes == (9_750_000_000, _TABLE_IQ4_NL)
    assert listed.lookup_files == built.lookup_files


def _counted(repo: str, count: int, shape: ModelShape) -> ModelInfo:
    model = ModelInfo(
        id=repo,
        family_id=repo.lower(),
        name=repo.split("/")[-1],
        parameter_count=count,
        is_moe=True,
        shape=shape,
    )
    fill_moe_from_shape(model)
    return model


@pytest.mark.parametrize(
    ("repo", "count", "with_table"),
    [
        # GGUF metadata counts the table; a count read from "35B" does not.
        ("bartowski/Qwen4-35B-A3B-GGUF", 56_376_690_560, True),
        ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", 35_000_000_000, False),
        ("agentionai/Qwen4-35B-A3B-AP-GGUF", 35_896_231_808, False),
        # A pruned 19B with its 20.5B table.
        ("webmp3/Unofficial-Qwen4-19B-A3B-GGUF", 39_401_452_672, True),
    ],
)
def test_the_size_in_a_qwen4_name_tells_whether_the_count_has_the_table(
    repo, count, with_table
):
    assert counts_lookup_table(_counted(repo, count, _qwen4_shape())) is with_table


@pytest.mark.parametrize(
    ("repo", "count", "with_table"),
    [
        ("AtomicChat/Qwen3.8-Flash-Next-GGUF", 176_943_899_520, True),
        # The whole model without its table.
        ("agentionai/Qwen3.8-Flash-Next-Gyro-GGUF", 125_743_653_760, False),
        # 256 of 512 experts, with the table; and a pruned build without it.
        (
            "FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V3-GGUF",
            116_514_464_640,
            True,
        ),
        ("agentionai/Qwen3.8-Flash-Next-Gyro-Coder-GGUF", 65_314_218_880, False),
    ],
)
def test_without_a_size_in_the_name_the_experts_tell(repo, count, with_table):
    shape = parse_model_shape(CONFIGS["Qwen/Qwen3.8-Flash-Next"])
    assert shape is not None

    assert counts_lookup_table(_counted(repo, count, shape)) is with_table


def test_a_count_from_the_name_reads_like_the_full_count():
    # 0.6.9 read ISTA-DASLab's "35B" as 14.5B resident and 1.0B active, so a
    # token read 7% of the file instead of about 11%.
    named = _counted(
        "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", 35_000_000_000, _qwen4_shape()
    )
    full = _counted("ggml-org/Qwen4-35B-A3B-GGUF", 55_518_065_792, _qwen4_shape())

    assert resident_params(named) == 35_000_000_000
    assert resident_params(full) == 55_518_065_792 - _QWEN4_TABLE
    assert named.parameter_count_active == pytest.approx(
        full.parameter_count_active, rel=0.02
    )
    assert _active_ratio(named) == pytest.approx(_active_ratio(full), rel=0.02)


def test_run_stops_before_llama_cpp_without_the_table_file(tmp_path, monkeypatch):
    import typer

    from whichllm.commands.run import _llama_cli_args

    model = _ista()
    iq2 = next(v for v in model.gguf_variants if v.quant_type == "IQ2_S")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(typer.Exit):
        _llama_cli_args(model, iq2, _row(model, iq2), 4096, cpu_only=False)

    table = tmp_path / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf"
    table.parent.mkdir()
    table.write_bytes(b"")
    args = _llama_cli_args(model, iq2, _row(model, iq2), 4096, cpu_only=False)
    assert args[-2:] == ["--ple", "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"]


def test_a_real_size_next_to_a_table_file_stays_resident_whole():
    # anik-jha's 16GB build is a 13.4 GB REAP50 file next to the same table
    # file. The table (11.5 GB) fits under 90% of it, so the share-of-file
    # estimate took it out and a 16 GB M5 ranked it first at 341 tok/s.
    model = _qwen4(
        "anik-jha/Qwen4-35B-A3B-16GB-GGUF",
        [
            ("Qwen4-35B-A3B-16GB-REAP50-UD-Q4_K_XL.gguf", 13_390_000_000),
            ("Qwen4-35B-A3B-ngram-table-IQ4_NL.gguf_file", _TABLE_IQ4_NL),
        ],
        35_000_000_000,
    )
    variant = model.gguf_variants[0]

    assert resident_weight_bytes(model, variant) == 13_390_000_000
    recipe = build_recipe(_row(model, variant), 4096)
    assert recipe is not None
    assert recipe.lookup_file == "Qwen4-35B-A3B-ngram-table-IQ4_NL.gguf_file"


def test_a_whole_build_next_to_marked_builds_keeps_its_table_on_disk():
    # agentionai marks the builds without the table "noPLE" and publishes
    # whole ones beside them, so an unmarked file there holds the table.
    model = _qwen4(
        "agentionai/Qwen4-35B-A3B-AP-GGUF",
        [
            ("Qwen4-35B-A3B-AP-Q4_K_XL-noPLE.gguf", 23_100_000_000),
            ("Qwen4-35B-A3B-Q8_0.gguf", 59_980_000_000),
            ("Qwen4-35B-A3B-Q8_0-PLE.gguf", _TABLE_Q8_0),
        ],
        35_896_231_808,
    )
    whole = next(v for v in model.gguf_variants if v.quant_type == "Q8_0")
    marked = next(v for v in model.gguf_variants if v.quant_type == "Q4_K_XL")

    assert resident_weight_bytes(model, marked) == 23_100_000_000
    assert resident_weight_bytes(model, whole) < 40_000_000_000
    assert separate_lookup_file(model, whole) is None
    assert separate_lookup_file(model, marked) == LookupFile(
        "Qwen4-35B-A3B-Q8_0-PLE.gguf", _TABLE_Q8_0
    )


@pytest.mark.parametrize(
    ("repo", "filename", "size", "count"),
    [
        (
            "Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF",
            "Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf",
            19_562_020_064,
            35_037_607_040,
        ),
        (
            "banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF",
            "Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF-IQ2_XS.gguf",
            14_700_000_000,
            35_896_231_808,
        ),
    ],
)
def test_a_count_without_the_table_keeps_the_file_resident_whole(
    repo, filename, size, count
):
    # The table is in another repository, so no table file gives it away.
    # Yanyun233's 19.6 GB file ranked first on a 16 GB M5 as needing 9.4 GB.
    model = _qwen4(repo, [(filename, size)], count)
    variant = model.gguf_variants[0]

    assert resident_weight_bytes(model, variant) == size
    assert leaves_lookup_out(model, variant)
    recipe = build_recipe(_row(model, variant), 4096)
    assert recipe is not None
    assert "--ple" not in recipe.llama_cpp
    assert any("no file of the table alone" in note for note in recipe.notes)


def test_a_count_with_the_table_makes_a_table_file_next_to_it_a_spare():
    # AtomicChat's whole 37.9 GB file sits next to a table file. It read as
    # 37.9 GB resident and its command asked for the table a second time.
    model = _qwen4(
        "AtomicChat/Qwen4-35B-A3B-GGUF",
        [
            ("Qwen4-35B-A3B-AD-Q4_K_M-v2.gguf", 37_900_000_000),
            ("engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf", _TABLE_IQ4_NL),
        ],
        55_518_065_792,
    )
    variant = model.gguf_variants[0]

    assert 23_000_000_000 < resident_weight_bytes(model, variant) < 27_000_000_000
    assert separate_lookup_file(model, variant) is None


@pytest.mark.parametrize(
    ("repo", "siblings", "table_inside"),
    [
        # A whole build with no table file next to it.
        (
            "kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF",
            [("Qwen4-35B-A3B-Q4_0-ROCmFP4-STRIX_LEAN.gguf", 34_510_000_000)],
            True,
        ),
        # A whole build next to spare copies of the table. It read as 22.9 GB
        # resident, and its command added a second table.
        (
            "Xylolabs/Qwen4-35B-A3B-GGUF",
            [
                ("Qwen4-35B-A3B-IQ1_M.gguf", 22_905_848_352),
                ("ple-Qwen4-35B-A3B-IQ4_NL.gguf", 11_520_258_304),
            ],
            True,
        ),
        # The table is in the file next to it.
        (
            "anik-jha/Qwen4-35B-A3B-Uncensored-16GB-GGUF",
            [
                ("Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", 21_700_000_000),
                ("Qwen4-35B-A3B-ngram-IQ4_NL.gguf_file", _TABLE_IQ4_NL),
            ],
            False,
        ),
        # The table is in another repository.
        (
            "someone/Qwen4-35B-A3B-Trunk-GGUF",
            [("Qwen4-35B-A3B-Trunk-Q4_K_M.gguf", 21_700_000_000)],
            False,
        ),
    ],
)
def test_the_file_size_tells_when_the_count_is_only_the_names(
    repo, siblings, table_inside
):
    model = _qwen4(repo, siblings, 35_000_000_000)
    variant = model.gguf_variants[0]
    size = siblings[0][1]
    resident = resident_weight_bytes(model, variant)

    assert leaves_lookup_out(model, variant) is not table_inside
    if table_inside:
        assert resident <= size - _TABLE_IQ4_NL * 0.99
    else:
        assert resident == size


def test_a_size_in_the_name_can_count_the_table():
    # 180B is all of Flash-Next's 176.9B, the 51.2B table included.
    model = dataclasses.replace(
        _flash_next_model(),
        id="FINAL-Bench/POCKET-Darwin-180B-GGUF",
        parameter_count=176_943_899_520,
    )

    assert counts_lookup_table(model)
    assert resident_params(model) == 176_943_899_520 - model.shape.lookup_params

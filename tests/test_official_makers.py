"""Makers whose safetensors repos are ranked by their GGUF uploads."""

from __future__ import annotations

import json
from importlib.resources import files

import pytest

from whichllm.engine.ranker import rank_models
from whichllm.engine.ranking_sources import _OFFICIAL_ORGS, _TRUSTED_CONVERTERS
from whichllm.engine.ranking_variants import _iter_candidate_variants
from whichllm.hardware.types import GPUInfo, HardwareInfo
from whichllm.models.types import GGUFVariant, ModelInfo

_GB = 10**9

# Organizations in aa_names.json that must not be treated as official, each
# with the reason. A new name in that file fails the test below until its
# maker is listed as official or added here.
_NOT_OFFICIAL = {
    "AMAImedia": "re-uploads Ling",
    "KarLexAI": "re-uploads Kimi",
    "RadixArk": "re-uploads Muse Glimmer",
    "baidu": "llama.cpp does not run ERNIE 5.5",
    "LGAI-EXAONE": "K-EXAONE 2.0 has no GGUF above 2 bits",
}


def test_every_scored_maker_is_official_or_a_known_exception():
    data = json.loads(files("whichllm.data").joinpath("aa_names.json").read_text())
    orgs = {
        repo.split("/", 1)[0]
        for repos in data["names"].values()
        if isinstance(repos, list)
        for repo in repos
    }

    assert orgs - _OFFICIAL_ORGS - _TRUSTED_CONVERTERS == _NOT_OFFICIAL.keys()
    assert not _OFFICIAL_ORGS & _NOT_OFFICIAL.keys()


def _maker_model(model_id: str) -> ModelInfo:
    return ModelInfo(
        id=model_id,
        family_id=model_id.casefold(),
        name=model_id.rsplit("/", 1)[-1],
        parameter_count=29_776_626_688,
        downloads=99_000,
    )


def _upload(model: ModelInfo) -> ModelInfo:
    return ModelInfo(
        id=f"unsloth/{model.name}-GGUF",
        family_id=model.family_id,
        name=f"{model.name}-GGUF",
        parameter_count=27_854_794_240,
        downloads=2_000_000,
        base_model=model.id,
        base_model_relation="quantized",
        tags=(f"base_model:{model.id}", f"base_model:quantized:{model.id}"),
        gguf_variants=[
            GGUFVariant(
                filename=f"{model.name}-{quant}.gguf",
                quant_type=quant,
                file_size_bytes=size,
            )
            for quant, size in (("Q4_K_M", 17 * _GB), ("Q6_K", 23 * _GB))
        ],
    )


@pytest.mark.parametrize(
    "model_id",
    ["meta-models/Muse-Glimmer-1.5-30B", "Nanbeige/Nanbeige4.3-33B"],
)
def test_a_listed_maker_offers_the_files_of_its_uploads(model_id):
    model = _maker_model(model_id)

    candidates = _iter_candidate_variants(model, None, (_upload(model),))

    assert [(v.quant_type, v.file_size_bytes) for v in candidates] == [
        ("Q4_K_M", 17 * _GB),
        ("Q6_K", 23 * _GB),
    ]


def test_a_model_llama_cpp_cannot_run_gets_no_gguf_candidates():
    """Uploads of Inkling-Small exist, but only a fork of llama.cpp loads them."""
    model = _maker_model("thinkingmachines/Inkling-Small")
    model.architecture = "inkling"

    assert _iter_candidate_variants(model, None, (_upload(model),)) == [None]


def test_muse_glimmer_fits_a_24_gb_card_by_its_gguf():
    """At FP16 it takes 60 GB, so an RTX 4090 showed only a derivative."""
    model = _maker_model("meta-models/Muse-Glimmer-1.5-30B")
    hardware = HardwareInfo(
        gpus=[
            GPUInfo(
                name="RTX 4090",
                vendor="nvidia",
                vram_bytes=24 * 1024**3,
                memory_bandwidth_gbps=1008.0,
                compute_capability=(8, 9),
            )
        ],
        cpu_name="CPU",
        cpu_cores=16,
        ram_bytes=64 * 1024**3,
        disk_free_bytes=1024**4,
        os="linux",
    )

    best = rank_models(
        [model, _upload(model)], hardware, benchmark_scores={model.id: 100.0}
    )[0]

    assert best.model.id == model.id
    assert best.gguf_variant is not None
    assert best.fit_type == "full_gpu"

"""CLI entry point using typer.

The CLI implementation is split by responsibility:

- ``cli_shared`` for shared console, async, version, and error helpers
- ``cli_validation`` for option validation, hardware overrides, and filters
- ``cli_models`` for model loading, lookup, dependency, and script helpers
- ``cli_commands`` for command execution bodies

This module only defines the Typer app and command signatures.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from whichllm.cli_commands import (
    bench_command,
    engines_command,
    hardware_command,
    main_command,
    plan_command,
    report_command,
    run_command,
    snippet_command,
    upgrade_command,
)
from whichllm.cli_shared import _print_version, _tolerate_narrow_encodings
from whichllm.utils import context_length_option

_tolerate_narrow_encodings()

app = typer.Typer(
    name="llm-checker",
    help="Find the best LLM that runs on your hardware.",
    no_args_is_help=False,
    invoke_without_command=True,
)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    show_version: bool = typer.Option(
        False,
        "--version",
        "-v",
        help="Show version and exit",
        callback=_print_version,
        is_eager=True,
    ),
    refresh: bool = typer.Option(
        False, "--refresh", help="Ignore cache and re-fetch models"
    ),
    top: int = typer.Option(10, "--top", "-n", help="Number of top models to show"),
    context_length: int = typer.Option(
        4096,
        "--context-length",
        "-c",
        parser=context_length_option,
        metavar="CONTEXT_LENGTH",
        help="Context length for KV cache estimation (e.g. 4096, 64k, 128k)",
    ),
    quant: Optional[str] = typer.Option(
        None, "--quant", "-q", help="Filter by quantization type (e.g. Q4_K_M)"
    ),
    min_speed: Optional[float] = typer.Option(
        None, "--min-speed", help="Exact minimum tok/s filter"
    ),
    speed: str = typer.Option(
        "any",
        "--speed",
        help="Speed preset filter: any | usable | fast",
    ),
    fit: str = typer.Option(
        "any",
        "--fit",
        help="Runtime fit filter: any | gpu | full-gpu",
    ),
    gpu_only: bool = typer.Option(
        False,
        "--gpu-only",
        help="Only show models that fit fully in GPU VRAM",
    ),
    evidence: str = typer.Option(
        "any",
        "--evidence",
        help="Benchmark evidence filter: strict | base | any",
    ),
    direct: bool = typer.Option(
        False,
        "--direct",
        help="Alias of --evidence strict",
    ),
    status: bool = typer.Option(
        False,
        "--status",
        help="Show runtime columns (default; kept for compatibility)",
    ),
    details: bool = typer.Option(
        False,
        "--details",
        help="Show Downloads metadata instead of runtime columns",
    ),
    min_params: Optional[float] = typer.Option(
        None,
        "--min-params",
        help="Minimum effective parameter size in billions (e.g. 7)",
    ),
    profile: str = typer.Option(
        "general",
        "--profile",
        help="Ranking profile: general | coding | vision | math | any",
    ),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
    markdown_output: bool = typer.Option(
        False,
        "--markdown",
        "-m",
        help="Output as GitHub-Flavored Markdown",
    ),
    cpu_only: bool = typer.Option(
        False, "--cpu-only", help="Ignore GPU and run in CPU-only mode"
    ),
    gpu: Optional[list[str]] = typer.Option(
        None,
        "--gpu",
        help="Simulate GPU(s), e.g. 'RTX 4090', '2x RTX 4090', or repeat --gpu",
    ),
    vram: Optional[float] = typer.Option(
        None,
        "--vram",
        help="Override simulated GPU VRAM or detected GPU usable VRAM in GB",
    ),
    bandwidth: Optional[float] = typer.Option(
        None,
        "--bandwidth",
        help="Override the selected GPU's memory bandwidth in GB/s",
    ),
    ram_bandwidth: Optional[float] = typer.Option(
        None,
        "--ram-bandwidth",
        help=(
            "Override system RAM bandwidth in GB/s (CPU-side decode, MoE "
            "experts in RAM; also an iGPU or unified memory)"
        ),
    ),
    gpu_index: Optional[int] = typer.Option(
        None,
        "--gpu-index",
        help="Detected GPU index to override when multiple GPUs are present",
    ),
    vram_headroom: str = typer.Option(
        "auto",
        "--vram-headroom",
        help="Reserve GPU memory for runtime overhead: auto | none | 1GB | 10%",
    ),
    ram_budget: Optional[str] = typer.Option(
        None,
        "--ram-budget",
        help="RAM budget for offload: available | 8GB | 50%",
    ),
    ignore_disk: bool = typer.Option(
        False,
        "--ignore-disk",
        help="Skip the free-disk-space check; RAM and VRAM checks still apply",
    ),
    disk_path: Optional[str] = typer.Option(
        None,
        "--disk-path",
        metavar="PATH",
        help="Measure free space on the volume holding PATH instead of the home directory",
    ),
    lm_studio_path: Optional[list[Path]] = typer.Option(
        None,
        "--lm-studio-path",
        help="Additional LM Studio model library path (repeatable)",
    ),
    live: bool = typer.Option(
        False,
        "--live",
        help="Fetch from Hugging Face and benchmark sites instead of the daily index",
    ),
):
    """Detect hardware and recommend the best local LLMs."""
    return main_command(
        ctx,
        refresh=refresh,
        top=top,
        context_length=context_length,
        quant=quant,
        min_speed=min_speed,
        speed=speed,
        fit=fit,
        gpu_only=gpu_only,
        evidence=evidence,
        direct=direct,
        status=status,
        details=details,
        min_params=min_params,
        profile=profile,
        json_output=json_output,
        markdown_output=markdown_output,
        cpu_only=cpu_only,
        gpu=gpu,
        vram=vram,
        bandwidth=bandwidth,
        ram_bandwidth=ram_bandwidth,
        gpu_index=gpu_index,
        vram_headroom=vram_headroom,
        ram_budget=ram_budget,
        ignore_disk=ignore_disk,
        disk_path=disk_path,
        lm_studio_path=lm_studio_path,
        live=live,
    )


@app.command()
def plan(
    model_name: str = typer.Argument(..., help="Model name or HuggingFace repo ID"),
    context_length: int = typer.Option(
        4096,
        "--context-length",
        "-c",
        parser=context_length_option,
        metavar="CONTEXT_LENGTH",
        help="Context length for KV cache estimation (e.g. 4096, 64k, 128k)",
    ),
    quant: Optional[str] = typer.Option(
        None, "--quant", "-q", help="Target quantization (default: Q4_K_M)"
    ),
    rent: bool = typer.Option(
        False,
        "--rent",
        help="Also list cloud GPUs that hold the model, with current hourly prices",
    ),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
    refresh: bool = typer.Option(
        False, "--refresh", help="Ignore cache and re-fetch models"
    ),
):
    """Show what GPU you need to run a specific model."""
    return plan_command(
        model_name=model_name,
        context_length=context_length,
        quant=quant,
        rent=rent,
        json_output=json_output,
        refresh=refresh,
    )


@app.command()
def upgrade(
    target_gpus: list[str] = typer.Argument(
        ...,
        help="GPUs to compare against (e.g. 'RTX 4090' 'RTX 5090' 'H100')",
    ),
    context_length: int = typer.Option(
        8192,
        "--context-length",
        "-c",
        parser=context_length_option,
        metavar="CONTEXT_LENGTH",
        help="Context length for ranking (e.g. 8192, 64k, 128k)",
    ),
    top: int = typer.Option(3, "--top", "-n", help="Best-N models to compare per GPU"),
    profile: str = typer.Option("general", "--profile", help="Ranking profile"),
    cpu_only: bool = typer.Option(
        False, "--cpu-only", help="Compare against a CPU-only baseline"
    ),
    json_output: bool = typer.Option(False, "--json"),
    refresh: bool = typer.Option(False, "--refresh"),
):
    """Compare the current machine against potential GPU upgrades.

    For each GPU passed on the command line, simulate a system with the same
    CPU/RAM but that GPU, run the ranker, and show the best-N models you'd
    be able to run. Useful for answering "is upgrading from a 3090 to a 4090
    worth it?" — the table shows the quality jump and the speed jump for
    each option.
    """
    return upgrade_command(
        target_gpus=target_gpus,
        context_length=context_length,
        top=top,
        profile=profile,
        cpu_only=cpu_only,
        json_output=json_output,
        refresh=refresh,
    )


@app.command()
def run(
    model_name: Optional[str] = typer.Argument(
        None, help="Model to run (default: auto-pick best)"
    ),
    context_length: int = typer.Option(
        4096,
        "--context-length",
        "-c",
        parser=context_length_option,
        metavar="CONTEXT_LENGTH",
        help="Context length (e.g. 4096, 64k, 128k)",
    ),
    quant: Optional[str] = typer.Option(
        None, "--quant", "-q", help="Quantization type"
    ),
    refresh: bool = typer.Option(False, "--refresh", help="Ignore cache"),
    cpu_only: bool = typer.Option(False, "--cpu-only", help="CPU-only mode"),
    lm_studio_path: Optional[list[Path]] = typer.Option(
        None,
        "--lm-studio-path",
        help="Additional LM Studio model library path (repeatable)",
    ),
):
    """Download and chat with a model. Picks the best one if none specified."""
    return run_command(
        model_name=model_name,
        context_length=context_length,
        quant=quant,
        refresh=refresh,
        cpu_only=cpu_only,
        lm_studio_path=lm_studio_path,
    )


@app.command()
def bench(
    model_name: Optional[str] = typer.Argument(
        None, help="Model to measure (default: auto-pick best)"
    ),
    backend: str = typer.Option(
        "auto",
        "--backend",
        help="Runtime: auto | llama-server | ollama | lm-studio | openai",
    ),
    url: Optional[str] = typer.Option(
        None, "--url", help="Base URL of the server for --backend openai"
    ),
    engine: Optional[str] = typer.Option(
        None, "--engine", help="Engine behind --url (e.g. vllm, sglang)"
    ),
    served_model: Optional[str] = typer.Option(
        None, "--model", help="Name the server knows the model by (--backend openai)"
    ),
    context_length: int = typer.Option(
        4096,
        "--context-length",
        "-c",
        parser=context_length_option,
        metavar="CONTEXT_LENGTH",
        help="Context length (e.g. 4096, 64k, 128k)",
    ),
    quant: Optional[str] = typer.Option(
        None, "--quant", "-q", help="Quantization type"
    ),
    runs: int = typer.Option(3, "--runs", help="Measured runs, after one warm-up"),
    tokens: int = typer.Option(128, "--tokens", help="Tokens to generate per run"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the download prompt"),
    refresh: bool = typer.Option(False, "--refresh", help="Ignore cache"),
    cpu_only: bool = typer.Option(False, "--cpu-only", help="CPU-only mode"),
    lm_studio_path: Optional[list[Path]] = typer.Option(
        None,
        "--lm-studio-path",
        help="Additional LM Studio model library path (repeatable)",
    ),
):
    """Measure a model's real speed and save it next to the estimate."""
    return bench_command(
        model_name=model_name,
        backend=backend,
        url=url,
        engine=engine,
        served_model=served_model,
        quant=quant,
        context_length=context_length,
        runs=runs,
        tokens=tokens,
        yes=yes,
        refresh=refresh,
        cpu_only=cpu_only,
        lm_studio_path=lm_studio_path,
    )


@app.command()
def report(
    file: Optional[Path] = typer.Option(
        None, "--file", help="Report to share (default: the latest from bench)"
    ),
    print_only: bool = typer.Option(
        False, "--print", help="Show the text and open nothing"
    ),
    manual: bool = typer.Option(
        False, "--manual", help="Report a speed you measured yourself"
    ),
    engine: Optional[str] = typer.Option(
        None, "--engine", help="Engine for --manual (e.g. mlx, vllm)"
    ),
    served_model: Optional[str] = typer.Option(
        None, "--model", help="Model for --manual"
    ),
    tok_per_sec: Optional[float] = typer.Option(
        None, "--tok-per-sec", help="Measured speed for --manual"
    ),
    quant: Optional[str] = typer.Option(
        None, "--quant", "-q", help="Quantization for --manual"
    ),
    context_length: int = typer.Option(
        4096,
        "--context-length",
        "-c",
        parser=context_length_option,
        metavar="CONTEXT_LENGTH",
        help="Context length for --manual (e.g. 4096, 64k, 128k)",
    ),
):
    """Share a measurement: show it, then open a prefilled GitHub issue."""
    return report_command(
        file=file,
        print_only=print_only,
        manual=manual,
        engine=engine,
        served_model=served_model,
        tok_per_sec=tok_per_sec,
        quant=quant,
        context_length=context_length,
    )


@app.command()
def snippet(
    model_name: Optional[str] = typer.Argument(
        None, help="Model to show snippet for (default: auto-pick best)"
    ),
    quant: Optional[str] = typer.Option(
        None, "--quant", "-q", help="Quantization type"
    ),
    refresh: bool = typer.Option(False, "--refresh", help="Ignore cache"),
):
    """Print a ready-to-run Python script for a model."""
    return snippet_command(
        model_name=model_name,
        quant=quant,
        refresh=refresh,
    )


@app.command()
def hardware(
    cpu_only: bool = typer.Option(
        False, "--cpu-only", help="Ignore GPU and run in CPU-only mode"
    ),
    gpu: Optional[list[str]] = typer.Option(
        None,
        "--gpu",
        help="Simulate GPU(s), e.g. 'RTX 4090', '2x RTX 4090', or repeat --gpu",
    ),
    vram: Optional[float] = typer.Option(
        None,
        "--vram",
        help="Override simulated GPU VRAM or detected GPU usable VRAM in GB",
    ),
    bandwidth: Optional[float] = typer.Option(
        None,
        "--bandwidth",
        help="Override the selected GPU's memory bandwidth in GB/s",
    ),
    ram_bandwidth: Optional[float] = typer.Option(
        None,
        "--ram-bandwidth",
        help=(
            "Override system RAM bandwidth in GB/s (CPU-side decode, MoE "
            "experts in RAM; also an iGPU or unified memory)"
        ),
    ),
    gpu_index: Optional[int] = typer.Option(
        None,
        "--gpu-index",
        help="Detected GPU index to override when multiple GPUs are present",
    ),
    ignore_disk: bool = typer.Option(
        False,
        "--ignore-disk",
        help="Skip the free-disk-space check; RAM and VRAM checks still apply",
    ),
    disk_path: Optional[str] = typer.Option(
        None,
        "--disk-path",
        metavar="PATH",
        help="Measure free space on the volume holding PATH instead of the home directory",
    ),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
):
    """Show detected hardware information only."""
    return hardware_command(
        json_output=json_output,
        cpu_only=cpu_only,
        gpu=gpu,
        vram=vram,
        bandwidth=bandwidth,
        ram_bandwidth=ram_bandwidth,
        gpu_index=gpu_index,
        ignore_disk=ignore_disk,
        disk_path=disk_path,
    )


@app.command()
def engines(
    cpu_only: bool = typer.Option(
        False, "--cpu-only", help="Ignore GPU and run in CPU-only mode"
    ),
    gpu: Optional[list[str]] = typer.Option(
        None,
        "--gpu",
        help="Simulate GPU(s), e.g. 'RTX 4090', '2x RTX 4090', or repeat --gpu",
    ),
    vram: Optional[float] = typer.Option(
        None,
        "--vram",
        help="Override simulated GPU VRAM or detected GPU usable VRAM in GB",
    ),
    gpu_index: Optional[int] = typer.Option(
        None,
        "--gpu-index",
        help="Detected GPU index to override when multiple GPUs are present",
    ),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
):
    """Show which inference engines run on this machine, and why not."""
    return engines_command(
        cpu_only=cpu_only,
        gpu=gpu,
        vram=vram,
        gpu_index=gpu_index,
        json_output=json_output,
    )


__all__ = [
    "app",
    "main",
    "plan",
    "upgrade",
    "run",
    "bench",
    "snippet",
    "hardware",
    "engines",
]

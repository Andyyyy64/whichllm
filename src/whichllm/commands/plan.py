"""Implementation bodies for Typer CLI commands."""

from __future__ import annotations

import sys

import typer

from whichllm.cli_models import (
    _search_model,
)
from whichllm.cli_options import _validate_quant
from whichllm.cli_shared import _format_fetch_error, _run_async, console


from whichllm.cli_models import _looks_like_hf_repo_id, _raise_repo_fetch_error


def plan_command(
    *,
    model_name: str,
    context_length: int,
    quant: str | None,
    rent: bool,
    json_output: bool,
    refresh: bool,
) -> None:
    """Show what GPU you need to run a specific model."""
    _validate_quant(quant)
    from rich.progress import Progress, SpinnerColumn, TextColumn

    from whichllm.models.cache import load_cache, save_cache
    from whichllm.models.fetcher import (
        ModelFetchReport,
        dicts_to_models,
        fetch_models,
        models_to_dicts,
    )
    from whichllm.models.hf import fetch_model_by_id
    from whichllm.models.index_client import load_index
    from whichllm.output.display import display_plan, display_plan_json

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Loading models...", total=None)
        catalog = load_index(refresh=refresh)
        cached_data = None if refresh or catalog is not None else load_cache()
        if catalog is not None:
            models = catalog.models
        else:
            models = dicts_to_models(cached_data) if cached_data is not None else []
        query_lower = model_name.lower()
        model = next((m for m in models if m.id.lower() == query_lower), None)

        if model is None and _looks_like_hf_repo_id(model_name):
            progress.update(task, description="Fetching repository from HuggingFace...")
            try:
                model = _run_async(fetch_model_by_id(model_name))
            except Exception as e:
                _raise_repo_fetch_error(model_name, e)
            if model is None:
                console.print(
                    f"[red]Hugging Face repository '{model_name}' does not expose "
                    "enough model metadata to estimate memory.[/]"
                )
                raise typer.Exit(code=1)
        elif catalog is None and cached_data is None:
            progress.update(task, description="Fetching models from HuggingFace...")
            try:
                report = ModelFetchReport()
                models = _run_async(fetch_models(include_vision=True, report=report))
                save_cache(
                    models_to_dicts(models),
                    include_vision=True,
                    complete=report.complete,
                )
            except Exception as e:
                console.print(
                    f"[red]Error fetching models:[/] {_format_fetch_error(e)}"
                )
                sys.exit(1)

    if model is None:
        model = _search_model(models, model_name)

    # Exact KV sizes come from the model's config.json; without it the plan
    # keeps the parameter-count estimate.
    from whichllm.models.shape_fetch import fetch_family_shapes

    try:
        _run_async(fetch_family_shapes([model], [model.family_id]))
    except Exception:
        pass

    target_quant = quant.upper() if quant else "Q4_K_M"

    if not rent:
        if json_output:
            display_plan_json(model, context_length, target_quant)
        else:
            console.print()
            display_plan(model, context_length, target_quant)
            console.print()
        return

    from whichllm.engine.rental import rental_options
    from whichllm.hardware.rental_prices import RentalPricesError, fetch_rental_prices
    from whichllm.output.display import display_rental

    options, updated_at, error = [], None, None
    try:
        price_list = fetch_rental_prices()
    except RentalPricesError as e:
        error = str(e)
    else:
        updated_at = price_list.updated_at
        options = rental_options(model, context_length, target_quant, price_list.prices)

    if json_output:
        rental = _rental_json(options, updated_at, error)
        display_plan_json(model, context_length, target_quant, rental=rental)
    else:
        console.print()
        display_plan(model, context_length, target_quant)
        console.print()
        display_rental(options, target_quant, updated_at, error)
        console.print()


def _rental_json(options: list, updated_at: str | None, error: str | None) -> dict:
    from whichllm.hardware.rental_prices import SOURCE_NAME

    return {
        "source": SOURCE_NAME,
        "updated_at": updated_at,
        "error": error,
        "gpus": [
            {
                "name": option.price.gpu,
                "vram_gb": option.price.vram_gb,
                "usd_per_hour": option.price.usd_per_hour,
                "cloud": option.price.cloud,
                "estimated_tok_per_sec": round(option.estimated_tok_per_sec, 1),
                "url": option.price.url,
            }
            for option in options
        ],
    }

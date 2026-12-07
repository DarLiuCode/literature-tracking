"""litpipe command-line interface."""

from __future__ import annotations

import logging
import shutil
from datetime import date, datetime
from importlib import resources
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console

from litpipe.config import ConfigError, load_config, load_env
from litpipe.zotero_client import ZoteroClient, ZoteroError

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Find, rank and file new papers into Zotero.")
console = Console()
log = logging.getLogger("litpipe")

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="Path to config.yaml")]
EnvOpt = Annotated[Path, typer.Option("--env-file", help="Path to .env")]


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging")] = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if not verbose:
        for noisy in ("httpx", "httpx2", "httpcore", "sentence_transformers", "urllib3", "filelock", "huggingface_hub"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


def _fail(msg: str, code: int = 1) -> typer.Exit:
    console.print(f"[red]error:[/red] {msg}")
    return typer.Exit(code)


def make_zotero(env_file: Path) -> ZoteroClient:
    """Factory, patched in tests."""
    return ZoteroClient.from_env(load_env(env_file))


@app.command()
def init(
    config: ConfigOpt = Path("config.yaml"),
    env_file: EnvOpt = Path(".env"),
) -> None:
    """Create config.yaml and .env from templates and verify Zotero credentials."""
    templates = resources.files("litpipe") / "templates"
    for target, name in ((config, "config.yaml"), (env_file, "env.example")):
        if target.exists():
            console.print(f"{target} exists, leaving it untouched")
        else:
            with resources.as_file(templates / name) as src:
                shutil.copy(src, target)
            console.print(f"created {target}")
    try:
        env = load_env(env_file)
    except ConfigError as e:
        console.print(f"[yellow]{e}[/yellow]\nFill in {env_file}, then run `litpipe init` again to verify.")
        return
    try:
        zc = make_zotero(env_file)
        info = zc.verify()
    except ZoteroError as e:
        raise _fail(f"{e}\nCheck ZOTERO_LIBRARY_ID / ZOTERO_API_KEY in {env_file}.")
    write = ZoteroClient.has_write_access(info, env.zotero_library_type, env.zotero_library_id)
    console.print(f"[green]Zotero key OK[/green] ({env.zotero_library_type} library {env.zotero_library_id})")
    if not write:
        console.print("[yellow]warning:[/yellow] key has no write access; `litpipe run` needs it (dry runs work).")
    if not env.openalex_mailto:
        console.print("[yellow]warning:[/yellow] OPENALEX_MAILTO is empty; OpenAlex requests will use the common pool.")
    try:
        load_config(config)
    except ConfigError as e:
        raise _fail(str(e))


@app.command()
def collections(env_file: EnvOpt = Path(".env")) -> None:
    """Print the Zotero collection tree (name and full path)."""
    try:
        zc = make_zotero(env_file)
        lines = zc.tree_lines()
    except (ConfigError, ZoteroError) as e:
        raise _fail(str(e))
    if not lines:
        console.print("(no collections)")
    for line in lines:
        console.print(line, markup=False, highlight=False)


# -- run -------------------------------------------------------------------
def make_embedder(cfg):  # type: ignore[no-untyped-def]
    from litpipe.embed import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(cfg.embedding.model, cfg.embedding.batch_size)


def make_sources(cfg, env):  # type: ignore[no-untyped-def]
    from litpipe.http import HttpClient
    from litpipe.pipeline import build_sources

    return build_sources(cfg, env, HttpClient())


def make_noter(cfg, env):  # type: ignore[no-untyped-def]
    from litpipe.llm import AnthropicNoter

    return AnthropicNoter(cfg.llm, env.anthropic_api_key)


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise typer.BadParameter(f"expected YYYY-MM-DD, got {value!r}")


def print_area_table(res, threshold: float, limit: int) -> None:  # type: ignore[no-untyped-def]
    from rich.table import Table

    title = f"{res.area}  (profile {res.profile_size} items, since {res.since}, {res.fetched} fetched, {res.new} new)"
    table = Table(title=title, title_justify="left", show_lines=False)
    table.add_column("score", justify="right")
    table.add_column("title", overflow="fold")
    table.add_column("source")
    table.add_column("year", justify="right")
    for c in res.scored[:limit]:
        style = None if c.score >= threshold else "dim"
        table.add_row(f"{c.score:.3f}", c.title, c.source, str(c.year or ""), style=style)
    if res.scored[limit:]:
        table.caption = f"... {len(res.scored) - limit} more below"
    console.print(table)


@app.command()
def run(
    area: Annotated[Optional[str], typer.Option("--area", help="Only run this area")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Fetch and rank only; write nothing to Zotero or state")] = False,
    since: Annotated[Optional[str], typer.Option("--since", help="Override start date (YYYY-MM-DD)")] = None,
    no_llm: Annotated[bool, typer.Option("--no-llm", help="Skip LLM notes even if enabled")] = False,
    config: ConfigOpt = Path("config.yaml"),
    env_file: EnvOpt = Path(".env"),
) -> None:
    """Run the pipeline for all areas (or one)."""
    from litpipe.pipeline import Pipeline
    from litpipe.state import State

    since_date = _parse_date(since)
    try:
        cfg = load_config(config)
        env = load_env(env_file)
        areas = [cfg.area(area)] if area else cfg.areas
        zc = make_zotero(env_file)
    except (ConfigError, ZoteroError) as e:
        raise _fail(str(e))
    noter = None
    if cfg.llm.enabled and not no_llm and not dry_run:
        noter = make_noter(cfg, env)
    state = State(cfg.state_path)
    try:
        pipe = Pipeline(cfg, zc, state, make_embedder(cfg), make_sources(cfg, env), noter, dry_run=dry_run)
        report = pipe.run(areas, since_date)
    except ZoteroError as e:
        raise _fail(str(e))
    finally:
        state.close()

    for res in report.results:
        if dry_run:
            print_area_table(res, cfg.ranking.threshold, max(cfg.ranking.max_per_area_per_run, 15))
        if res.status == "error":
            console.print(f"[red]{res.area}: failed[/red] - {res.error}")
        else:
            verb = "would add" if dry_run else "added"
            n = len(res.selected) if dry_run else res.written
            console.print(f"[bold]{res.area}[/bold]: {verb} {n} "
                          f"({res.fetched} fetched, {res.new} new, threshold {cfg.ranking.threshold})")
        for w in res.warnings:
            console.print(f"  [yellow]warning:[/yellow] {w}")
    if report.all_failed:
        raise typer.Exit(1)


# -- digest / status ------------------------------------------------------
@app.command()
def digest(
    days: Annotated[int, typer.Option("--days", min=1, help="Include items surfaced in the last N days")] = 1,
    config: ConfigOpt = Path("config.yaml"),
    env_file: EnvOpt = Path(".env"),
) -> None:
    """Write a markdown digest of recently added items to digests/YYYY-MM-DD.md."""
    from litpipe.digest import render_digest, write_digest
    from litpipe.state import State

    try:
        cfg = load_config(config)
        env = load_env(env_file, require_zotero=False)
    except ConfigError as e:
        raise _fail(str(e))
    state = State(cfg.state_path)
    try:
        text = render_digest(state, days, library_type=env.zotero_library_type, library_id=env.zotero_library_id,
                             area_order=[a.name for a in cfg.areas])
    finally:
        state.close()
    path = write_digest(text, cfg.digest_dir)
    console.print(f"wrote {path}")


@app.command()
def status(config: ConfigOpt = Path("config.yaml")) -> None:
    """Show the last run per area, counts, and the current threshold."""
    from rich.table import Table

    from litpipe.state import State

    try:
        cfg = load_config(config)
    except ConfigError as e:
        raise _fail(str(e))
    state = State(cfg.state_path)
    try:
        runs, counts = state.last_runs(), state.surfaced_counts()
        last_ok = {a.name: state.last_success(a.name) for a in cfg.areas}
    finally:
        state.close()
    table = Table(title=f"threshold {cfg.ranking.threshold} · top_k {cfg.ranking.top_k} · "
                        f"max {cfg.ranking.max_per_area_per_run}/area/run · LLM {'on' if cfg.llm.enabled else 'off'}",
                  title_justify="left")
    for col in ("area", "last run", "status", "fetched", "new", "added", "last success", "total added", "note"):
        table.add_column(col, overflow="fold")
    names = [a.name for a in cfg.areas] + sorted(set(runs) - {a.name for a in cfg.areas})
    for name in names:
        r = runs.get(name)
        ok = last_ok.get(name)
        if r is None:
            table.add_row(name, "never", "-", "", "", "", "", str(counts.get(name, 0)), "")
            continue
        style = {"ok": "green", "partial": "yellow", "error": "red"}.get(r.status, "")
        table.add_row(name, f"{r.started_at.astimezone():%Y-%m-%d %H:%M}", f"[{style}]{r.status}[/{style}]",
                      str(r.n_fetched), str(r.n_new), str(r.n_written),
                      f"{ok.astimezone():%Y-%m-%d %H:%M}" if ok else "never", str(counts.get(name, 0)),
                      (r.message or "")[:120])
    console.print(table)

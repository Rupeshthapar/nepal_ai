"""
scripts/manage_data.py
"""
import shutil
import sys
from pathlib import Path

import orjson
import typer
from loguru import logger
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.config import get_settings
from rag.indexer import KnowledgeIndexer

app = typer.Typer(help="Nepal AI knowledge base management CLI")
console = Console()

VALID_DOMAINS = ["legal", "history", "cultural"]
REQUIRED_FIELDS = ["id", "title", "content_en", "content_np", "category", "source_name"]


def _validate_document(doc: dict) -> list[str]:
    errors = []
    for field in REQUIRED_FIELDS:
        if field not in doc or not doc[field]:
            errors.append(f"Missing required field: {field!r}")
    return errors


@app.command("validate")
def validate_cmd(file: Path = typer.Option(..., help="Path to JSON file to validate")):
    """Validate a JSON file before adding it."""
    if not file.exists():
        console.print(f"[red]File not found: {file}[/red]")
        raise typer.Exit(1)
    try:
        data = orjson.loads(file.read_bytes())
    except Exception as exc:
        console.print(f"[red]Invalid JSON: {exc}[/red]")
        raise typer.Exit(1)
    docs = data if isinstance(data, list) else [data]
    all_ok = True
    for i, doc in enumerate(docs):
        errors = _validate_document(doc)
        if errors:
            all_ok = False
            console.print(f"[red]Document {i} (id={doc.get('id', '?')}): {errors}[/red]")
        else:
            console.print(f"[green]OK Document {i} (id={doc.get('id')}) is valid[/green]")
    if not all_ok:
        raise typer.Exit(1)
    console.print(f"[bold green]All {len(docs)} document(s) are valid.[/bold green]")


@app.command("add")
def add_cmd(
    domain: str = typer.Option(..., help="Domain: legal | history | cultural"),
    file: Path = typer.Option(..., help="Path to JSON file to add"),
    no_reindex: bool = typer.Option(False, "--no-reindex", is_flag=True, help="Skip re-indexing"),
):
    """Add a new JSON data file to a domain and re-index."""
    if domain not in VALID_DOMAINS:
        console.print(f"[red]Invalid domain. Choose from: {VALID_DOMAINS}[/red]")
        raise typer.Exit(1)
    if not file.exists():
        console.print(f"[red]File not found: {file}[/red]")
        raise typer.Exit(1)
    try:
        data = orjson.loads(file.read_bytes())
    except Exception as exc:
        console.print(f"[red]Invalid JSON: {exc}[/red]")
        raise typer.Exit(1)
    docs = data if isinstance(data, list) else [data]
    for i, doc in enumerate(docs):
        errors = _validate_document(doc)
        if errors:
            console.print(f"[red]Validation failed for document {i}: {errors}[/red]")
            raise typer.Exit(1)
    cfg = get_settings()
    dest_dir = cfg.data_dir / domain
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / file.name
    shutil.copy2(file, dest_file)
    console.print(f"[green]Copied {file.name} to {dest_file}[/green]")
    if not no_reindex:
        reindex_cmd(domain=domain)


@app.command("reindex")
def reindex_cmd(
    domain: str = typer.Option("all", help="Domain: legal | history | cultural | all"),
):
    """Re-build the FAISS index for one or all domains."""
    domains = VALID_DOMAINS if domain == "all" else [domain]
    for d in domains:
        if d not in VALID_DOMAINS:
            console.print(f"[red]Invalid domain: {d}[/red]")
            continue
        console.print(f"[yellow]Re-indexing domain: {d}...[/yellow]")
        try:
            indexer = KnowledgeIndexer()
            indexer.build_index(d)
            console.print(f"[green]Domain {d!r} indexed successfully.[/green]")
        except Exception as exc:
            console.print(f"[red]Failed to index {d!r}: {exc}[/red]")
            logger.exception(exc)


@app.command("list")
def list_cmd(
    domain: str = typer.Option(..., help="Domain: legal | history | cultural"),
):
    """List all documents in a domain."""
    cfg = get_settings()
    data_dir = cfg.data_dir / domain
    if not data_dir.exists():
        console.print(f"[red]No data directory for domain {domain!r}[/red]")
        raise typer.Exit(1)
    table = Table(title=f"Documents in {domain!r} domain")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Title", style="white")
    table.add_column("Category", style="green")
    table.add_column("Source", style="yellow")
    count = 0
    for json_file in sorted(data_dir.glob("*.json")):
        try:
            docs = orjson.loads(json_file.read_bytes())
            if not isinstance(docs, list):
                docs = [docs]
            for doc in docs:
                table.add_row(
                    doc.get("id", "-"),
                    doc.get("title", "-")[:60],
                    doc.get("category", "-"),
                    doc.get("source_name", "-")[:30],
                )
                count += 1
        except Exception as exc:
            console.print(f"[red]Error reading {json_file}: {exc}[/red]")
    console.print(table)
    console.print(f"Total: {count} document(s)")


@app.command("delete")
def delete_cmd(
    domain: str = typer.Option(..., help="Domain: legal | history | cultural"),
    doc_id: str = typer.Option(..., help="Document ID to delete"),
    no_reindex: bool = typer.Option(False, "--no-reindex", is_flag=True, help="Skip re-indexing"),
):
    """Remove a document by ID from a domain."""
    cfg = get_settings()
    data_dir = cfg.data_dir / domain
    found = False
    for json_file in sorted(data_dir.glob("*.json")):
        docs = orjson.loads(json_file.read_bytes())
        if not isinstance(docs, list):
            docs = [docs]
        filtered = [d for d in docs if d.get("id") != doc_id]
        if len(filtered) < len(docs):
            found = True
            json_file.write_bytes(orjson.dumps(filtered, option=orjson.OPT_INDENT_2))
            console.print(f"[green]Deleted {doc_id!r} from {json_file.name}[/green]")
    if not found:
        console.print(f"[yellow]Document ID {doc_id!r} not found in domain {domain!r}[/yellow]")
        raise typer.Exit(1)
    if not no_reindex:
        reindex_cmd(domain=domain)


if __name__ == "__main__":
    app()

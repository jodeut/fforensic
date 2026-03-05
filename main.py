#!/usr/bin/env python3
import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.rule import Rule

from src.rag_system import ForensikRAG
from src.report_exporter import generate_report
from src.timeline_extractor import extract_timeline
from src.contradiction_extractor import extract_contradictions
from src.entity_extractor import extract_entities

console = Console()

CONFIDENCE_COLORS = {"high": "green", "medium": "yellow", "low": "red", "none": "red"}
ENTITY_COLORS = {"PERSON": "cyan", "ORT": "green", "ORG": "yellow"}

WIDERSPRUECHE_QUERY = (
    "Welche Widersprüche und Unstimmigkeiten gibt es zwischen den Zeugenaussagen "
    "in den Dokumenten? Vergleiche alle Aussagen zu Zeitpunkten, Orten, "
    "Personenbeschreibungen und Handlungsabläufen systematisch und liste jeden "
    "Widerspruch einzeln auf."
)


def cmd_index(rag: ForensikRAG, args: list[str]):
    if args:
        path = Path(args[0])
        if not path.exists():
            console.print(f"[red]Datei nicht gefunden: {path}[/red]")
            return
        n = rag.index_document(path)
        if n == 0:
            console.print(f"[yellow]Bereits indexiert: {path.name}[/yellow]")
        else:
            console.print(f"[green]{n} Chunks indexiert: {path.name}[/green]")
    else:
        console.print("[cyan]Indexiere alle Dokumente aus 'forensik_dokumente'...[/cyan]")
        results = rag.index_all()
        if not results:
            console.print("[yellow]Keine Dokumente gefunden. Dateien in den Ordner 'forensik_dokumente' legen.[/yellow]")
            return
        for name, result in results.items():
            if isinstance(result, int):
                status = f"[green]{result} Chunks[/green]" if result > 0 else "[yellow]Bereits indexiert[/yellow]"
            else:
                status = f"[red]{result}[/red]"
            console.print(f"  {name}: {status}")


def cmd_query(rag: ForensikRAG, question: str):
    with console.status("[cyan]Analysiere Dokumente...[/cyan]"):
        result = rag.query(question)

    color = CONFIDENCE_COLORS.get(result["confidence"], "white")
    console.print(Panel(
        result["answer"],
        title=f"Analyse  |  Konfidenz: [{color}]{result['confidence']}[/{color}]  |  Modell: {result['model']}",
        border_style="blue",
    ))

    if result["sources"]:
        console.print(f"[dim]Quellen: {', '.join(result['sources'])}[/dim]")

    passages = result.get("passages", [])
    if passages:
        console.print()
        console.print(Rule("[dim]Relevante Textpassagen[/dim]", style="dim"))
        for p in passages:
            preview = p["text"][:250].replace("\n", " ")
            if len(p["text"]) > 250:
                preview += "..."
            console.print(f"[dim][{p['source']}, Abschnitt {p['chunk']}][/dim]")
            console.print(f"[dim]{preview}[/dim]")
            console.print()


def cmd_reindex(rag: ForensikRAG):
    console.print("[yellow]Loesche bestehenden Index und indexiere neu...[/yellow]")
    rag.reset_index()
    results = rag.index_all()
    if not results:
        console.print("[yellow]Keine Dokumente gefunden.[/yellow]")
        return
    for name, result in results.items():
        if isinstance(result, int):
            status = f"[green]{result} Chunks[/green]" if result > 0 else "[yellow]Bereits indexiert[/yellow]"
        else:
            status = f"[red]{result}[/red]"
        console.print(f"  {name}: {status}")
    console.print("[green]Reindex abgeschlossen.[/green]")


def cmd_timeline(rag: ForensikRAG):
    if rag.collection.count() == 0:
        console.print("[yellow]Keine Dokumente indexiert.[/yellow]")
        return

    with console.status("[cyan]Extrahiere Zeitleiste aus allen Dokumenten...[/cyan]"):
        events = extract_timeline(rag.llm, rag._get_model_name(), rag.collection)

    if not events:
        console.print("[yellow]Keine Zeitangaben in den Dokumenten gefunden.[/yellow]")
        return

    table = Table(title=f"Zeitleiste ({len(events)} Ereignisse)", show_lines=True)
    table.add_column("Zeitpunkt", style="cyan", min_width=20)
    table.add_column("Ereignis", min_width=40)
    table.add_column("Quelle", style="dim", min_width=15)

    for event in events:
        time_label = event.timestamp_text or event.timestamp_iso
        if event.uncertain:
            time_label = f"[yellow]{time_label} [UNSICHER][/yellow]"
        table.add_row(time_label, event.event, event.source)

    console.print(table)


def cmd_widersprueche(rag: ForensikRAG):
    if rag.collection.count() == 0:
        console.print("[yellow]Keine Dokumente indexiert.[/yellow]")
        return

    with console.status("[cyan]Analysiere Dokumente auf Widersprueche...[/cyan]"):
        result = rag.query(WIDERSPRUECHE_QUERY)

    color = CONFIDENCE_COLORS.get(result["confidence"], "white")
    console.print(Panel(
        result["answer"],
        title=f"Widerspruchsanalyse  |  Konfidenz: [{color}]{result['confidence']}[/{color}]  |  Modell: {result['model']}",
        border_style="red",
    ))

    if result["sources"]:
        console.print(f"[dim]Quellen: {', '.join(result['sources'])}[/dim]")

    # Zusaetzlich strukturierte Tabelle aus dediziertem Extractor
    with console.status("[cyan]Erstelle strukturierte Uebersicht...[/cyan]"):
        contradictions = extract_contradictions(rag.llm, rag._get_model_name(), rag.collection)

    if contradictions:
        console.print()
        console.print(Rule("[dim]Strukturierte Uebersicht[/dim]", style="dim"))
        table = Table(show_lines=True)
        table.add_column("Thema", style="bold", min_width=18)
        table.add_column("Quelle A", style="cyan", min_width=14)
        table.add_column("Aussage A", min_width=28)
        table.add_column("Quelle B", style="cyan", min_width=14)
        table.add_column("Aussage B", min_width=28)
        for c in contradictions:
            table.add_row(c.topic, c.source_a, c.claim_a, c.source_b, c.claim_b)
        console.print(table)


def cmd_entitaeten(rag: ForensikRAG):
    if rag.collection.count() == 0:
        console.print("[yellow]Keine Dokumente indexiert.[/yellow]")
        return

    with console.status("[cyan]Extrahiere Entitaeten aus allen Dokumenten...[/cyan]"):
        entities = extract_entities(rag.llm, rag._get_model_name(), rag.collection)

    if not entities:
        console.print("[yellow]Keine Entitaeten gefunden.[/yellow]")
        return

    table = Table(title=f"Entitaeten ({len(entities)} gefunden)", show_lines=True)
    table.add_column("Typ", min_width=8)
    table.add_column("Name", min_width=20)
    table.add_column("Beschreibung", min_width=35)
    table.add_column("Quelle", style="dim", min_width=15)

    for e in entities:
        color = ENTITY_COLORS.get(e.type, "white")
        table.add_row(f"[{color}]{e.type}[/{color}]", e.name, e.context, e.source)

    console.print(table)


def cmd_history(rag: ForensikRAG, args: list[str]):
    entries = rag.audit.read_log()
    if not entries:
        console.print("[yellow]Keine Eintraege im Audit-Log.[/yellow]")
        return

    search = args[0].lower() if args else None
    if search:
        entries = [
            e for e in entries
            if search in e.get("query", "").lower() or search in e.get("response", "").lower()
        ]
        if not entries:
            console.print(f"[yellow]Keine Eintraege fuer '{args[0]}' gefunden.[/yellow]")
            return

    display = entries[-20:]
    table = Table(title=f"Analyse-Historie ({len(display)} von {len(entries)} Eintraegen)", show_lines=True)
    table.add_column("Zeitstempel", style="dim", min_width=19)
    table.add_column("Frage", min_width=40)
    table.add_column("Konfidenz", min_width=8)
    table.add_column("Quellen", style="dim", min_width=20)

    for entry in display:
        color = CONFIDENCE_COLORS.get(entry.get("confidence", ""), "white")
        conf = f"[{color}]{entry.get('confidence', '?')}[/{color}]"
        table.add_row(
            entry.get("timestamp", "")[:19],
            entry.get("query", "")[:60],
            conf,
            ", ".join(entry.get("sources_used", [])),
        )

    console.print(table)


def cmd_export(rag: ForensikRAG):
    stats = rag.stats()
    timeline = None
    if rag.collection.count() > 0:
        with console.status("[cyan]Extrahiere Zeitleiste...[/cyan]"):
            timeline = extract_timeline(rag.llm, rag._get_model_name(), rag.collection)
    with console.status("[cyan]Generiere Bericht...[/cyan]"):
        path = generate_report(
            audit_logger=rag.audit,
            documents=stats["documents"],
            model=rag._get_model_name(),
            timeline=timeline,
        )
    console.print(f"[green]Bericht exportiert:[/green] {path}")


def cmd_stats(rag: ForensikRAG):
    stats = rag.stats()
    table = Table(title="System Status")
    table.add_column("Metrik", style="cyan")
    table.add_column("Wert")
    table.add_row("Dokumente indexiert", str(stats["document_count"]))
    table.add_row("Chunks gesamt", str(stats["total_chunks"]))
    table.add_row("Audit-Eintraege", str(stats["audit_entries"]))
    console.print(table)

    if stats["documents"]:
        console.print("\nIndexierte Dokumente:")
        for doc in stats["documents"]:
            console.print(f"  - {doc}")


def interactive_mode(rag: ForensikRAG):
    console.print(Panel(
        "[bold]Forensisches Dokumentenanalyse-System[/bold]\n\n"
        "Befehle:\n"
        "  [cyan]index[/cyan]           - Alle Dokumente indexieren\n"
        "  [cyan]index <datei>[/cyan]   - Einzelne Datei indexieren\n"
        "  [cyan]reindex[/cyan]         - Index loeschen und neu aufbauen\n"
        "  [cyan]stats[/cyan]           - System-Status anzeigen\n"
        "  [cyan]timeline[/cyan]        - Zeitleiste aller Ereignisse anzeigen\n"
        "  [cyan]widersprueche[/cyan]   - Widersprueche zwischen Dokumenten finden\n"
        "  [cyan]entitaeten[/cyan]      - Personen, Orte und Organisationen auflisten\n"
        "  [cyan]history[/cyan]         - Letzte Analysen anzeigen\n"
        "  [cyan]history <suche>[/cyan] - Analysen durchsuchen\n"
        "  [cyan]export[/cyan]          - Analysebericht als Markdown exportieren\n"
        "  [cyan]exit[/cyan]            - Beenden\n\n"
        "Oder direkt eine Frage eingeben.",
        border_style="green",
        title="Bereit",
    ))

    while True:
        try:
            user_input = console.input("\n[bold cyan]>[/bold cyan] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Beendet.[/dim]")
            break

        if not user_input:
            continue

        parts = user_input.split(maxsplit=1)
        cmd = parts[0].lower()

        if cmd == "exit":
            console.print("[dim]Beendet.[/dim]")
            break
        elif cmd == "index":
            cmd_index(rag, parts[1:] if len(parts) > 1 else [])
        elif cmd == "reindex":
            cmd_reindex(rag)
        elif cmd == "stats":
            cmd_stats(rag)
        elif cmd == "timeline":
            cmd_timeline(rag)
        elif cmd == "widersprueche":
            cmd_widersprueche(rag)
        elif cmd == "entitaeten":
            cmd_entitaeten(rag)
        elif cmd == "history":
            cmd_history(rag, parts[1:] if len(parts) > 1 else [])
        elif cmd == "export":
            cmd_export(rag)
        else:
            cmd_query(rag, user_input)


def main():
    if len(sys.argv) > 1 and sys.argv[1].lower() == "web":
        from src.web_ui import main as web_main
        web_main()
        return

    console.print("[dim]Starte System...[/dim]")
    try:
        rag = ForensikRAG()
        console.print("[green]System bereit.[/green]")
    except Exception as e:
        console.print(f"[red]Fehler beim Starten: {e}[/red]")
        console.print("[yellow]Hinweis: Ist der LM Studio Server gestartet? (http://127.0.0.1:1234)[/yellow]")
        sys.exit(1)

    if len(sys.argv) > 1:
        cmd = sys.argv[1].lower()
        if cmd == "index":
            cmd_index(rag, sys.argv[2:])
        elif cmd == "stats":
            cmd_stats(rag)
        elif cmd == "query" and len(sys.argv) > 2:
            cmd_query(rag, " ".join(sys.argv[2:]))
        else:
            console.print(f"[red]Unbekannter Befehl: {cmd}[/red]")
            console.print("Verwendung: python main.py [index|stats|query \"Frage\"|web]")
    else:
        interactive_mode(rag)


if __name__ == "__main__":
    main()

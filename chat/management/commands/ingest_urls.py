import json
from pathlib import Path

from django.conf import settings
from django.core.management import call_command
from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = 'Import the preconfigured web pages in knowledge/sources.json.'

    def add_arguments(self, parser):
        parser.add_argument('--file', default=str(settings.BASE_DIR / 'knowledge' / 'sources.json'))

    def handle(self, *args, **options):
        try:
            sources = json.loads(Path(options['file']).read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            raise CommandError(f'Cannot read source list: {exc}') from exc
        if not isinstance(sources, list) or not all(
            isinstance(s, dict) and isinstance(s.get('url'), str)
            and isinstance(s.get('publisher', ''), str) for s in sources
        ):
            raise CommandError('Source list must be an array of objects with a URL and optional publisher.')
        failures = 0
        for source in sources:
            try:
                call_command('ingest_url', source['url'], publisher=source.get('publisher', ''),
                             stdout=self.stdout, stderr=self.stderr)
            except CommandError as exc:
                failures += 1
                self.stderr.write(f"{source['url']}: {exc}")
        self.stdout.write(f'{len(sources) - failures} imported, {failures} failed.')
        if failures:
            raise CommandError('Some pages could not be imported. Successful imports were kept; rerun to retry.')

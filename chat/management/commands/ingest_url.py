import datetime
from urllib.error import URLError

from django.core.management.base import BaseCommand, CommandError

from ...ingestion import ingest_url


class Command(BaseCommand):
    help = 'Import a readable HTML web page into the chatbot knowledge base.'

    def add_arguments(self, parser):
        parser.add_argument('url')
        parser.add_argument('--title', help='Override the HTML page title')
        parser.add_argument('--publisher', default='', help='Organization that published the page')
        parser.add_argument('--last-reviewed', help='Date you checked the source, YYYY-MM-DD')

    def handle(self, *args, **options):
        try:
            reviewed = (datetime.date.fromisoformat(options['last_reviewed'])
                        if options['last_reviewed'] else None)
            doc, created = ingest_url(options['url'], title=options['title'],
                                      publisher=options['publisher'], last_reviewed=reviewed)
        except (ValueError, URLError, OSError, LookupError) as exc:
            raise CommandError(f'Could not ingest page: {exc}') from exc
        action = 'Created' if created else 'Updated'
        self.stdout.write(self.style.SUCCESS(f'{action} "{doc.title}" ({doc.chunks.count()} chunks).'))
        if doc.is_stale:
            self.stdout.write(self.style.WARNING(
                'This document needs review. Check the source before marking it reviewed.'))

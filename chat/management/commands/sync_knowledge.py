from django.core.management.base import BaseCommand, CommandError
 
from ...rag import sync_directory
 
 
class Command(BaseCommand):
    help = 'Sync the RAG knowledge dataset from a folder of .md/.txt files and re-embed anything that changed.'
 
    def add_arguments(self, parser):
        parser.add_argument('--dir', help='Folder to read (default: settings.RAG_KNOWLEDGE_DIR or BASE_DIR/knowledge)')
        parser.add_argument('--prune', action='store_true',
                            help='Delete documents whose files are gone (default: just deactivate them)')
        parser.add_argument('--force', action='store_true', help='Re-embed every file document, even unchanged ones')
        parser.add_argument('--dry-run', action='store_true', help='Show what would change without writing anything')
 
    def handle(self, *args, **opts):
        try:
            report = sync_directory(opts['dir'], prune=opts['prune'], force=opts['force'], dry_run=opts['dry_run'])
        except (FileNotFoundError, ValueError) as exc:
            raise CommandError(str(exc))
 
        styles = {
            'created': self.style.SUCCESS, 'updated': self.style.SUCCESS, 'reindexed': self.style.SUCCESS,
            'deactivated': self.style.WARNING, 'deleted': self.style.WARNING,
            'stale': self.style.ERROR,
        }
        for action, style in styles.items():
            for source in report[action]:
                self.stdout.write(style(f'  {action:<11} {source}'))
 
        summary = ', '.join(f'{len(v)} {k}' for k, v in report.items() if v and k != 'stale') or 'nothing to do'
        prefix = '[dry run] ' if opts['dry_run'] else ''
        self.stdout.write(f'{prefix}Knowledge sync: {summary}.')
        if report['stale']:
            self.stdout.write(self.style.ERROR(
                f'{len(report["stale"])} active document(s) are past their review date or have never been reviewed. '
                'Check them against their source, then update last_reviewed.'))
 
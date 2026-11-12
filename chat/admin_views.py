"""Staff-only operations for FloodAid."""

import logging
from datetime import timedelta
from math import ceil

from django.contrib import messages
from django.contrib.admin.views.decorators import staff_member_required
from django.db.models import Avg, Count, Q
from django.db.models.functions import TruncDate
from django.http import HttpResponseBadRequest
from django.shortcuts import redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from .models import ChatRequestLog, KnowledgeChunk, KnowledgeDocument
from .rag import index_document, sync_directory

logger = logging.getLogger(__name__)


def percentile_95(values):
    if not values:
        return 0
    values = sorted(values)
    return values[ceil(0.95 * len(values)) - 1]


@staff_member_required
def dashboard(request):
    """Admin1: health metrics. Admin3: usage logs."""
    now = timezone.now()

    last_day = ChatRequestLog.objects.filter(
        created_at__gte=now - timedelta(hours=24)
    )

    stats = last_day.aggregate(
        total=Count('id'),
        failures=Count('id', filter=~Q(error_code='')),
        avg_ms=Avg('latency_ms'),
    )

    total = stats['total'] or 0
    failures = stats['failures'] or 0

    last_week = ChatRequestLog.objects.filter(
        created_at__gte=now - timedelta(days=7)
    )

    daily_activity = (
        last_week
        .annotate(day=TruncDate('created_at'))
        .values('day')
        .annotate(
            total=Count('id'),
            failures=Count('id', filter=~Q(error_code='')),
        )
        .order_by('-day')
    )

    context = {
        'request_count': total,
        'failure_count': failures,
        'failure_rate': 100 * failures / total if total else 0,
        'average_latency': stats['avg_ms'] or 0,
        'p95_latency': percentile_95(
            list(last_day.values_list('latency_ms', flat=True))
        ),
        'total_queries': ChatRequestLog.objects.count(),
        'recent_queries': ChatRequestLog.objects.all()[:50],
        'daily_activity': daily_activity,
        'document_count': KnowledgeDocument.objects.count(),
        'active_documents': KnowledgeDocument.objects.filter(
            is_active=True
        ).count(),
        'chunk_count': KnowledgeChunk.objects.filter(
            document__is_active=True
        ).count(),
    }

    return render(request, 'chat/admin_dashboard.html', context)


@staff_member_required
@require_POST
def knowledge_action(request):
    """Admin2: clear or reload the searchable knowledge index."""
    action = request.POST.get('action')

    if action == 'clear':
        if request.POST.get('confirm') != 'clear':
            messages.error(request, 'Confirmation required.')
            return redirect('chat.admin_dashboard')

        deleted, _ = KnowledgeChunk.objects.all().delete()

        KnowledgeDocument.objects.update(
            indexed_hash='',
            embedding_model='',
            indexed_at=None,
        )

        messages.success(
            request,
            f'Cleared {deleted} knowledge chunks. '
            'Original documents were preserved.',
        )

    elif action == 'reload':
        try:
            report = sync_directory(force=True)

            manual_chunks = 0
            for document in KnowledgeDocument.objects.filter(
                origin='manual',
                is_active=True,
            ):
                manual_chunks += index_document(document)

            file_count = sum(
                len(report[key])
                for key in ('created', 'updated', 'reindexed')
            )

            messages.success(
                request,
                f'Reloaded {file_count} file documents and '
                f'{manual_chunks} manually managed chunks.',
            )

        except Exception:
            logger.exception('Knowledge reload failed')
            messages.error(
                request,
                'Knowledge reload failed. Check server logs.',
            )

    else:
        return HttpResponseBadRequest('Unknown action.')

    return redirect('chat.admin_dashboard')

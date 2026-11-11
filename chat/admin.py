import datetime
from django.contrib import admin, messages
from .models import KnowledgeChunk, KnowledgeDocument, Message
from .rag import index_document

@admin.register(Message)
class MessageAdmin(admin.ModelAdmin):
    list_display = ('created_at', 'session_key', 'role', 'text')
    list_filter = ('role',)
class KnowledgeChunkInline(admin.TabularInline):
    model = KnowledgeChunk
    fields = ('position', 'text')
    readonly_fields = ('position', 'text')
    extra = 0
    can_delete = False
    show_change_link = False
 
    def has_add_permission(self, request, obj=None):
        return False
 
 
class ReviewStatusFilter(admin.SimpleListFilter):
    title = 'review status'
    parameter_name = 'review'
 
    def lookups(self, request, model_admin):
        return [('stale', 'Needs review'), ('current', 'Reviewed and current')]
 
    def queryset(self, request, queryset):
        today = datetime.date.today()
        if self.value() == 'stale':
            return queryset.filter(review_by__isnull=True) | queryset.filter(review_by__lt=today)
        if self.value() == 'current':
            return queryset.filter(review_by__gte=today)
        return queryset
 
 
@admin.register(KnowledgeDocument)
class KnowledgeDocumentAdmin(admin.ModelAdmin):
    list_display = ('title', 'publisher', 'origin', 'is_active', 'last_reviewed', 'review_ok',
                    'chunk_count', 'up_to_date')
    list_filter = (ReviewStatusFilter, 'origin', 'is_active', 'publisher')
    search_fields = ('title', 'source', 'content', 'publisher')
    readonly_fields = ('origin', 'embedding_model', 'indexed_at', 'created_at', 'updated_at')
    inlines = [KnowledgeChunkInline]
    actions = ['reindex', 'activate', 'deactivate', 'mark_reviewed']
 
    def get_readonly_fields(self, request, obj=None):
        fields = list(super().get_readonly_fields(request, obj))
        if obj and obj.origin == 'file':
            # File documents are owned by the files; edit the file and run sync_knowledge.
            fields += ['source', 'title', 'content', 'publisher', 'source_url', 'last_reviewed', 'review_by']
        return fields
 
    def save_model(self, request, obj, form, change):
        super().save_model(request, obj, form, change)
        if obj.needs_reindex:
            count = index_document(obj)
            self.message_user(request, f'Re-indexed "{obj}" into {count} chunk(s).')
 
    @admin.display(description='Chunks')
    def chunk_count(self, obj):
        return obj.chunks.count()
 
    @admin.display(description='Review current', boolean=True)
    def review_ok(self, obj):
        return not obj.is_stale
 
    @admin.display(description='Indexed', boolean=True)
    def up_to_date(self, obj):
        return not obj.needs_reindex
 
    @admin.action(description='Re-index selected documents')
    def reindex(self, request, queryset):
        total = sum(index_document(doc) for doc in queryset)
        self.message_user(request, f'Re-indexed {queryset.count()} document(s), {total} chunk(s).', messages.SUCCESS)
 
    @admin.action(description='Activate selected documents')
    def activate(self, request, queryset):
        queryset.update(is_active=True)
 
    @admin.action(description='Deactivate selected documents (exclude from answers)')
    def deactivate(self, request, queryset):
        queryset.update(is_active=False)
 
    @admin.action(description='Mark selected manual documents as reviewed today')
    def mark_reviewed(self, request, queryset):
        manual = queryset.filter(origin='manual')
        for doc in manual:
            doc.last_reviewed, doc.review_by = datetime.date.today(), None  # save() recomputes review_by
            doc.save()
        skipped = queryset.count() - manual.count()
        msg = f'Marked {manual.count()} document(s) as reviewed.'
        if skipped:
            msg += f' Skipped {skipped} file document(s): update last_reviewed in the file and run sync_knowledge.'
        self.message_user(request, msg)
 
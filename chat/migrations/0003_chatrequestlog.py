from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('chat', '0002_knowledgedocument_knowledgechunk_and_more'),
    ]

    operations = [
        migrations.CreateModel(
            name='ChatRequestLog',
            fields=[
                ('id', models.BigAutoField(
                    auto_created=True,
                    primary_key=True,
                    serialize=False,
                    verbose_name='ID',
                )),
                ('created_at', models.DateTimeField(
                    auto_now_add=True, db_index=True,
                )),
                ('latency_ms', models.PositiveIntegerField(default=0)),
                ('category', models.CharField(
                    max_length=32, blank=True,
                )),
                ('error_code', models.CharField(
                    max_length=80, blank=True,
                )),
            ],
            options={'ordering': ['-created_at', '-id']},
        ),
    ]

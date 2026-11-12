from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [('chat', '0002_knowledgedocument_knowledgechunk_and_more')]
    operations = [migrations.AlterField(
        model_name='knowledgedocument', name='origin',
        field=models.CharField(choices=[('file', 'File'), ('manual', 'Manual'), ('url', 'Web page')],
                               default='manual', max_length=6),
    )]

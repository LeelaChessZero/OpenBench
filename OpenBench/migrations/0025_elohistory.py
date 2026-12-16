# Generated for EloHistory model

from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):

    dependencies = [
        ('OpenBench', '0024_network_scale_nps'),
    ]

    operations = [
        migrations.CreateModel(
            name='EloHistory',
            fields=[
                ('id', models.AutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('points', models.JSONField(blank=True, default=list)),
                ('test', models.OneToOneField(on_delete=django.db.models.deletion.CASCADE, related_name='elo_history', to='OpenBench.test')),
            ],
        ),
    ]

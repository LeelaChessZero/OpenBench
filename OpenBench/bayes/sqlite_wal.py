from django.db.backends.signals import connection_created

_REGISTERED = False


def _configure_sqlite(sender, connection, **kwargs):
    if connection.vendor != 'sqlite':
        return
    with connection.cursor() as cursor:
        cursor.execute('PRAGMA journal_mode=WAL;')
        cursor.execute('PRAGMA synchronous=NORMAL;')
        cursor.execute('PRAGMA busy_timeout=15000;')


def register_sqlite_wal():
    """Enable WAL mode and busy_timeout on SQLite connections only (no-op on PostgreSQL)."""
    global _REGISTERED
    if not _REGISTERED:
        connection_created.connect(_configure_sqlite, dispatch_uid='openbench_bayes_sqlite_wal')
        _REGISTERED = True

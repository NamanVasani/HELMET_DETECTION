"""Event storage: SQLite index, evidence images, plate OCR, retention and export.

The submodules hold the code; this package re-exports their names for convenience."""
from helmet.events.settings import (  # noqa: F401
    ROOT, STORAGE, DATE_RE, EVENT_RE, EVENT_CATEGORIES, REVIEW_STATUSES, _env_int, RETENTION_DAYS,
    KEEP_CONFIRMED, PRIVACY_MODE, TESSERACT, SCHEMA_VERSION,
)
from helmet.events.db import (  # noqa: F401
    _initialized, _init_lock, _row_values, _write_row, _initialize, _database, _validate_day, _validate_ref,
    record_audit, list_audit, get_setting, set_setting,
)
from helmet.events.association import (  # noqa: F401
    _center, _area, _inside, _distance, associate_objects, _crop, blur_regions,
)
from helmet.events.plates import (  # noqa: F401
    _STATE_CODES, _STANDARD_PLATE, _BH_PLATE, _TO_LETTER, _TO_DIGIT, _shape, normalize_plate, _tesseract,
    PLATE_LINE_HEIGHT, _plate_binary, _plate_row_split, read_plate_text,
)
from helmet.events.folders import (  # noqa: F401
    event_folder, migrate_event_categories,
)
from helmet.events.records import (  # noqa: F401
    save_event, list_events, _filters, query_events, event_stats, repeat_offenders, get_event, update_review,
    delete_event, bulk_apply,
)
from helmet.events.retention import (  # noqa: F401
    _event_dirs, clean_expired_events, import_storage,
)
from helmet.events.export import (  # noqa: F401
    EXPORT_FIELDS, _export_row, export_csv, export_zip,
)

"""Data pipeline: schema, I/O, versioning, cleaning, splitting, statistics, augmentation."""
from .schema import DataValidationError, Record, RecordError
from .io import read_records, write_records
from .versioning import DatasetStore, content_hash
from .clean import CleanConfig, CleanReport, clean
from .split import Splits, stratified_split, check_leakage, LeakageError
from .stats import dataset_stats, sample
from .augment import augment, register as register_generator

__all__ = [
    "DataValidationError", "Record", "RecordError", "read_records", "write_records",
    "DatasetStore", "content_hash", "CleanConfig", "CleanReport", "clean",
    "Splits", "stratified_split", "check_leakage", "LeakageError",
    "dataset_stats", "sample", "augment", "register_generator",
]

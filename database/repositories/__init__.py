"""Domain repository mixins for DatabaseManager."""

from database.repositories.attendance import AttendanceRepositoryMixin
from database.repositories.embeddings import EmbeddingRepositoryMixin
from database.repositories.employees import EmployeeRepositoryMixin
from database.repositories.occupancy import OccupancyRepositoryMixin
from database.repositories.security import SecurityRepositoryMixin

__all__ = [
    "AttendanceRepositoryMixin",
    "EmbeddingRepositoryMixin",
    "EmployeeRepositoryMixin",
    "OccupancyRepositoryMixin",
    "SecurityRepositoryMixin",
]

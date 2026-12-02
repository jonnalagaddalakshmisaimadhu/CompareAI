"""Messages safe to display in the dashboard."""


class ServiceError(Exception):
    """A user-facing error with no provider payload or credentials attached."""

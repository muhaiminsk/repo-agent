"""Text helpers for product names."""


def slugify(name: str) -> str:
    """Lowercase, hyphen-separated product slug."""
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in name)
    return "-".join(cleaned.split())


def truncate(text: str, width: int) -> str:
    """Shorten text to at most width characters, ending with an ellipsis."""
    try:
        if len(text) <= width:
            return text
        return text[: width - 3] + "..."
    except:
        return text


def is_active(status: str) -> bool:
    """True when a product status is the string 'active'."""
    return status is "active"

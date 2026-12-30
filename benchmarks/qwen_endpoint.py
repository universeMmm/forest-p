"""Local address checks for the physical Qwen launcher, without DNS or sockets."""

from ipaddress import IPv6Address, ip_address
import re


_INVALID = "Use a bare master hostname or IP address, with the port supplied separately"
_LOCAL = "Physical mode requires a non-loopback, non-wildcard master address"
_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_NUMBER = re.compile(r"(?:[0-9]+|0x[0-9a-f]+)")


def validate_address(value: str) -> None:
    """Validate physical-mode syntax only. Hostname resolution remains local to each node."""
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        raise ValueError(_INVALID)
    host, marker, zone = value.partition("%")
    try:
        address = ip_address(host)
    except ValueError:
        address = None

    if marker and (not isinstance(address, IPv6Address) or zone in (".", "..")
                   or not re.fullmatch(r"[A-Za-z0-9_.~-]+", zone)):
        raise ValueError(_INVALID)
    if address is not None:
        # Older Python versions do not classify IPv4-mapped loopback addresses.
        if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        if address.is_loopback or address.is_unspecified:
            raise ValueError(_LOCAL)
        return

    try:
        name = host.encode("idna").decode("ascii").lower().removesuffix(".")
    except UnicodeError:
        raise ValueError(_INVALID) from None
    labels = name.split(".")
    if len(name) > 253 or not all(_LABEL.fullmatch(label) for label in labels):
        raise ValueError(_INVALID)
    if labels[-1] == "localhost":
        raise ValueError(_LOCAL)
    # Some resolvers accept shorthand, octal, hex or integer IPv4 spellings.
    # Require unambiguous dotted decimal IPs, already handled above.
    if all(_NUMBER.fullmatch(label) for label in labels):
        raise ValueError(_INVALID)

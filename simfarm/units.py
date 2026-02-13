from __future__ import annotations

from pint import UnitRegistry


def build_unit_registry() -> UnitRegistry:
    ureg = UnitRegistry()

    # Domain-specific base units
    try:
        ureg.define("USD = [currency]")
    except Exception:
        pass

    try:
        ureg.define("cow = [cow]")
    except Exception:
        pass

    return ureg

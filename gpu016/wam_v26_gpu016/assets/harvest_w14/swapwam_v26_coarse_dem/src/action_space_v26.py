"""Compatibility re-export of Coarse-30m-DEM action space for Swap-WAM v2.6 Tier 1."""
from action_space_v26_coarse import (  # noqa: F401
    COARSE_DEM_GRID_M,
    MAX_CANDIDATES,
    MAX_LEGAL_EMPTY_SPEED,
    MAX_LEGAL_LOADED_SPEED,
    MIN_3D_LOADED_H,
    action_to_tokens_16x7,
    build_coarse_onboard_action_menu,
    build_coarse_outbound_waypoints,
    build_oracle_action_menu,
    sample_coarse_30m_bare_dem,
)

"""Import alias so students and RL scripts can directly do:

    from zhushan_render_client import RenderClient, RenderResult, RenderAPIError
"""
from client import RenderAPIError, RenderClient, RenderResult

__all__ = ["RenderClient", "RenderResult", "RenderAPIError"]

"""Network backends for collective-communication latency.

``backend`` defines the pluggable interface and the profile-based backend,
``message_size`` derives payload bytes from the latency DB's taint metadata,
``ns3_backend``/``ns3_runner`` wrap the ``dooly-collective`` ns-3 scenario (see
``ns3_backend/``) and provide the analytical ring model used to validate it.
"""

from .backend import (INTERFACE_VERSION, CollectiveRequest, CollectiveResult,
                      NetworkBackend, ProfileBackend)

__all__ = ["INTERFACE_VERSION", "CollectiveRequest", "CollectiveResult",
           "NetworkBackend", "ProfileBackend"]

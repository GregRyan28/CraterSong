"""cratersong: what a volcanic crater sounds like, and how deep its lava is."""
from .model import Air, Crater, sound_speed
from .multimodal import ground_response, loudest, response
from .infer import DepthFinder, listening_guide, overtones, pitch, spectrum
from .backwards import solve
from .shapes import load
from .trust import trust
__version__ = "0.4.1"
